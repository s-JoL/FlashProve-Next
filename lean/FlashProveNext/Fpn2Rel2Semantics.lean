/-
Semantics of the decoded Relation-2 descriptor on committed group cells. The wire format
stores polynomial ASTs and signed lookup blocks. Source tags and unsampled trace blocks
are absent from that format.
-/
import FlashProveNext.Fpn2Rel2Soundness

set_option autoImplicit false

namespace FlashProveNext.Rel2

open Finset Polynomial

/-- Group-indexed Boolean evaluation cells, before Reed–Solomon encoding and including blinding cells. -/
abbrev Witness := Nat → Nat → Fp3

/-- Little-endian Boolean points in the order used by the verifier's sparse weights. -/
def cubePoint (n i : Nat) : List Fp3 :=
  (List.range n).map (bit3 i)

/-- Interpret a PCS linear claim on the exact subcube selected by its descriptor placement. -/
def linearEval (w : Witness) (p : Place) (weight : List Fp3 → Fp3) : Fp3 :=
  Rel2.sum ((List.range (2 ^ p.bits)).map fun i =>
    (w p.group (p.offset + i)).mul (weight (cubePoint p.bits i)))

def Claim.Holds (w : Witness) (c : Claim) : Prop :=
  (linearEval w c.place c.weight).toField = c.value.toField

/-- View values before fixed-variable guards, in descriptor order. -/
def viewInputs (w : Witness) (views : List View) (r : List Fp3) : List Fp3 :=
  views.map fun v => linearEval w v.place (v.weight r)

/-- Evaluate the AST against the placed witness cells using the verifier's view and AST code. -/
def evalConstraint (w : Witness) (views : List View) (ch : List (List Fp3)) (pubIn : PublicInputs)
    (r z : List Fp3) (a : Ast) : Fp3 :=
  evalAst r z (viewVals views (viewInputs w views r) r) ch pubIn a

private theorem linearEval_canonical (w : Witness) (p : Place) (weight : List Fp3 → Fp3) :
    (linearEval w p weight).Canonical := by
  have fold : ∀ (xs : List Fp3) (v : Fp3),
      v.Canonical → (xs.foldl Fp3.add v).Canonical := by
    intro xs
    induction xs with
    | nil => exact fun _ h => h
    | cons x xs ih =>
      intro v _
      exact ih (v.add x) (Fp3.add_canonical v x)
  exact fold _ _ Fp3.zero_canonical

/-- Correct PCS view claims give the same guarded values as direct evaluation of the
placed witness cells, including shifts and fixed-coordinate restrictions. -/
theorem viewVals_eq_of_claims (w : Witness) (views : List View) (r vs : List Fp3)
    (hlen : views.length ≤ vs.length) (hcan : ∀ v ∈ vs, v.Canonical)
    (h : ∀ c ∈ viewClaims views r vs, c.Holds w) :
    viewVals views vs r = viewVals views (viewInputs w views r) r := by
  induction views generalizing vs with
  | nil => rfl
  | cons v views ih =>
    cases vs with
    | nil => simp at hlen
    | cons x xs =>
      have hhead : (⟨v.place, x, v.weight r⟩ : Claim).Holds w := h _ (by
        simp [viewClaims])
      have hx := Fp3.toField_injective (linearEval_canonical w v.place (v.weight r))
        (hcan x (by simp)) hhead
      have htail := ih xs (by simpa using hlen)
        (fun a ha => hcan a (List.mem_cons_of_mem _ ha)) (fun c hc => h c (by
          simp only [viewClaims, List.zip_cons_cons, List.map_cons]
          exact List.mem_cons_of_mem _ hc))
      simp only [viewVals, viewInputs, List.zip_cons_cons, List.map_cons]
      rw [hx]
      exact congrArg (List.cons (x.mul (fixedInd v.fixed r))) htail

/-- In the actual symbolic sumcheck, if the PCS claims hold of the opened cells, the
verifier's terminal equation evaluates the descriptor ASTs and Libra mask on those cells. -/
theorem sumcheck_terminal_of_openings {O : Rel3Oracles} {sc : SumcheckDesc}
    {ch : List (List Fp3)} {pubIn : PublicInputs} {s s' : VState} {out : List Claim}
    (h : SumcheckSpec O sc ch pubIn s out s') (w : Witness)
    (hopen : ∀ c ∈ out, c.Holds w) :
    ∃ (z ls : List Fp3) (rho : Fp3) (tr : Fp3 × List Fp3),
      (scLhs sc ch pubIn z ls tr.2 (viewInputs w sc.views tr.2)).toField +
        rho.toField * (linearEval w sc.mask (sparse (weights tr.2 sc.degree))).toField =
      tr.1.toField := by
  obtain ⟨g, c, _, tr, s1, _, vs, c', hvs, hfin, rfl, _⟩ := h
  have hview := viewVals_eq_of_claims w sc.views tr.2 vs
    (by rw [rel2_readN_length hvs]; omega)
    (rel2_fields_canonical hvs) (fun c hc => hopen c (List.mem_append_left _ hc))
  have hmask : (⟨sc.mask, atF vs sc.views.length, sparse (weights tr.2 sc.degree)⟩ : Claim).Holds w :=
    hopen _ (by simp [scClaims])
  have hfield := congrArg Fp3.toField hfin
  simp only [Fp3.toField_add, Fp3.toField_mul] at hfield
  let zs := squeezeList O sc.vars s.tr
  let ls := squeezeList O sc.constraints.length zs.2
  let rho := (ls.2.absorbBytes O.hFs (natLE 4 sc.vars ++ encodeFp3Bytes g)).squeezeFp3 O.hFs
  refine ⟨zs.1, ls.1, rho.1, tr, ?_⟩
  change (linearEval w sc.mask (sparse (weights tr.2 sc.degree))).toField =
    (atF vs sc.views.length).toField at hmask
  unfold scLhs
  rw [← hview, hmask]
  exact hfield

/-- The exact marginal asserted by one descriptor AST. The compiler inserts EqZc factors for
zerochecks and partial sums, and omits them for plain sum constraints. -/
noncomputable def constraintSum (w : Witness) (sc : SumcheckDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (z : List Fp3) (a : Ast) : Fp3Field :=
  ∑ i ∈ range (2 ^ sc.vars), (evalConstraint w sc.views ch pubIn (cubePoint sc.vars i) z a).toField

private theorem prod_range_toField (n : Nat) (f : Nat → Fp3) :
    (Rel2.prod ((List.range n).map f)).toField = ∏ i ∈ range n, (f i).toField := by
  induction n with
  | zero => simp [Rel2.prod, Rel2.one, Fp3.toField_one]
  | succ n ih =>
    rw [Finset.prod_range_succ, ← ih]
    simp only [Rel2.prod, List.range_succ, List.map_append, List.map_cons, List.map_nil,
      List.foldl_append, List.foldl_cons, List.foldl_nil, Fp3.toField_mul]

private theorem eqZc_cube (n z x : Nat) (hz : z < 2 ^ n) (hx : x < 2 ^ n) :
    (Rel2.prod ((List.range n).map fun i => eq1 (atF (cubePoint n z) i)
      (atF (cubePoint n x) i))).toField = if z = x then 1 else 0 := by
  rw [prod_range_toField]
  have hbit (j i : Nat) (hi : i ∈ range n) : atF (cubePoint n j) i = bit3 j i := by
    simp [atF, cubePoint, List.getElem?_range (mem_range.mp hi)]
  have heq (i : Nat) (hi : i ∈ range n) :
      (eq1 (atF (cubePoint n z) i) (atF (cubePoint n x) i)).toField =
        if z.testBit i = x.testBit i then 1 else 0 := by
    rw [hbit z i hi, hbit x i hi, eq1_toField]
    simp only [Nat.testBit_eq_decide_div_mod_eq, bit3]
    split <;> split <;> simp_all [Fp3.toField_one, Fp3.toField_zero]
  split
  · rename_i h
    exact Finset.prod_eq_one fun i hi => by rw [heq i hi, h, if_pos rfl]
  · rename_i h
    have hb : ∃ i ∈ range n, z.testBit i ≠ x.testBit i := by
      by_contra hn
      push Not at hn
      apply h
      refine Nat.eq_of_testBit_eq fun i => ?_
      by_cases hi : i < n
      · exact hn i (mem_range.mpr hi)
      · have hpow := Nat.pow_le_pow_right (by decide : 0 < (2 : Nat)) (by omega : n ≤ i)
        rw [Nat.testBit_lt_two_pow (hz.trans_le hpow), Nat.testBit_lt_two_pow (hx.trans_le hpow)]
    obtain ⟨i, hi, hd⟩ := hb
    exact Finset.prod_eq_zero hi (by rw [heq i hi, if_neg hd])

/-- A full equality-selector zerocheck is a row equation on the decoded witness. This is
the normal form before the encoder distributes the equality factor into the AST terms. -/
theorem zerocheck_row {w : Witness} {sc : SumcheckDesc} {ch : List (List Fp3)}
    {pubIn : PublicInputs} {a : Ast} {j : Nat} (hj : j < 2 ^ sc.vars)
    (h : constraintSum w sc ch pubIn (cubePoint sc.vars j)
      (.mul (.eqZc (List.range sc.vars)) a) = 0) :
    (evalConstraint w sc.views ch pubIn (cubePoint sc.vars j) (cubePoint sc.vars j) a).toField = 0 := by
  unfold constraintSum at h
  rw [Finset.sum_eq_single j] at h
  · simpa only [evalConstraint, evalAst, Fp3.toField_mul,
      eqZc_cube sc.vars j j hj hj, eq_self, if_true, one_mul] using h
  · intro i hi hij
    simp only [evalConstraint, evalAst, Fp3.toField_mul,
      eqZc_cube sc.vars j i hj (mem_range.mp hi), if_neg hij.symm, zero_mul]
  · exact fun hn => (hn (mem_range.mpr hj)).elim

/-- Keyed by the exact wire table ID and the uncompressed tuple. -/
abbrev LookupKey := Nat × List Fp3Field

structure LookupRow where
  key : LookupKey
  weight : Fp3Field

/-- Expand every non-mask leaf in a batch. The numerator is the query selector (one when omitted)
or the negative table multiplicity. Guards see the full batch point, including the block offset,
while AST variables see the local prefix, exactly as in `batchLeaf`. -/
noncomputable def lookupRows (w : Witness) (b : Batch) (ch : List (List Fp3))
    (pubIn : PublicInputs) : List LookupRow :=
  b.blocks.flatMap fun blk => (List.range (2 ^ blk.bits)).map fun i =>
    let r := cubePoint b.height (blk.offset + i)
    let vals := viewVals b.views (viewInputs w b.views r) r
    let ev := fun a => evalAst (r.take blk.bits) [] vals ch pubIn a
    ⟨(blk.tid, blk.cols.map fun a => (ev a).toField), ((blk.num.map ev).getD one).toField⟩

open Classical in
noncomputable def lookupKeys (rows : List LookupRow) : Finset LookupKey :=
  (rows.map LookupRow.key).toFinset

open Classical in
noncomputable def lookupBalance (rows : List LookupRow) (key : LookupKey) : Fp3Field :=
  (rows.map fun r => if r.key = key then r.weight else 0).sum

/-- The signed tuple multiset vanishes. The table role, selectors and multiplicity signs are in
the AST and lookup weights. The subsequent GKR mask leaves are separate from these rows. -/
def LookupHolds (rows : List LookupRow) : Prop :=
  ∀ key ∈ lookupKeys rows, lookupBalance rows key = 0

/-- The decoded relation, including every AST and every signed lookup block. The universal
Boolean selector specializes EqZc constraints to each of their indicated slices. -/
def WeldedInference (d : CircuitDesc) (pubIn : PublicInputs) (ch : List (List Fp3))
    (w : Witness) : Prop :=
  (∀ sc ∈ d.sumchecks, ∀ a ∈ sc.constraints, ∀ j < 2 ^ sc.vars,
    constraintSum w sc ch pubIn (cubePoint sc.vars j) a = 0) ∧
  ∀ b ∈ d.batches, LookupHolds (lookupRows w b ch pubIn)

/-- Cleared LogUp numerator for a fixed tuple fingerprint. It expands one term per distinct
tuple, so at a fingerprint pole only the residue associated with that key survives. -/
noncomputable def lookupNumerator (rows : List LookupRow) (fingerprint : LookupKey → Fp3Field) :
    Polynomial Fp3Field := by
  classical
  exact ∑ key ∈ lookupKeys rows, C (lookupBalance rows key) *
    ∏ other ∈ (lookupKeys rows).erase key, (X - C (fingerprint other))

open Classical in
theorem lookupHolds_of_numerator_eq_zero (rows : List LookupRow)
    (fingerprint : LookupKey → Fp3Field)
    (hinj : Set.InjOn fingerprint (lookupKeys rows : Set LookupKey))
    (h : lookupNumerator rows fingerprint = 0) : LookupHolds rows := by
  intro key hkey
  have he := congrArg (eval (fingerprint key)) h
  simp only [lookupNumerator, eval_finset_sum, eval_mul, eval_C, eval_prod, eval_sub, eval_X,
    eval_zero] at he
  rw [sum_eq_single key] at he
  · refine (mul_eq_zero.mp he).resolve_right (Finset.prod_ne_zero_iff.mpr ?_)
    intro other ho
    have hp := mem_erase.mp ho
    exact sub_ne_zero.mpr (fun e => hp.1 (hinj hp.2 hkey e.symm))
  · intro other _ hone
    rw [Finset.prod_eq_zero (mem_erase.mpr ⟨Ne.symm hone, hkey⟩) (sub_self _), mul_zero]
  · exact fun hn => (hn hkey).elim

theorem lookupNumerator_degree (rows : List LookupRow) (fingerprint : LookupKey → Fp3Field) :
    (lookupNumerator rows fingerprint).natDegree ≤ (lookupKeys rows).card := by
  classical
  unfold lookupNumerator
  refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun key _ => ?_
  calc (C (lookupBalance rows key) *
          ∏ other ∈ (lookupKeys rows).erase key, (X - C (fingerprint other))).natDegree
      ≤ (∏ other ∈ (lookupKeys rows).erase key, (X - C (fingerprint other))).natDegree :=
        natDegree_C_mul_le _ _
    _ ≤ ∑ other ∈ (lookupKeys rows).erase key, (X - C (fingerprint other)).natDegree :=
        natDegree_prod_le _ _
    _ = ((lookupKeys rows).erase key).card := by simp
    _ ≤ (lookupKeys rows).card := card_erase_le

noncomputable def lookupHarmonic (rows : List LookupRow) (fingerprint : LookupKey → Fp3Field)
    (gamma : Fp3Field) : Fp3Field :=
  ∑ key ∈ lookupKeys rows, lookupBalance rows key * (gamma - fingerprint key)⁻¹

open Classical in
/-- Avoiding poles, the weighted harmonic equation is equivalent to the numerator equation. -/
theorem lookupNumerator_eval_nonpole (rows : List LookupRow)
    (fingerprint : LookupKey → Fp3Field) (gamma : Fp3Field)
    (hnp : ∀ key ∈ lookupKeys rows, gamma ≠ fingerprint key) :
    (lookupNumerator rows fingerprint).eval gamma =
      (∏ key ∈ lookupKeys rows, (gamma - fingerprint key)) *
        lookupHarmonic rows fingerprint gamma := by
  simp only [lookupNumerator, lookupHarmonic, eval_finset_sum, eval_mul, eval_C, eval_prod,
    eval_sub, eval_X, Finset.mul_sum]
  refine Finset.sum_congr rfl fun key hk => ?_
  have hh := Finset.mul_prod_erase (lookupKeys rows) (fun x => gamma - fingerprint x) hk
  rw [← hh]
  have := sub_ne_zero.mpr (hnp key hk)
  field_simp

open Classical in
/-- A false weighted lookup escapes at at most `2T` values of gamma for `T` distinct tuples,
counting poles and the roots of the cleared numerator. The tuple compression must be injective
on the tuples in the fixed batch. -/
theorem lookup_gamma_escape (rows : List LookupRow) (fingerprint : LookupKey → Fp3Field)
    (hinj : Set.InjOn fingerprint (lookupKeys rows : Set LookupKey)) (hbad : ¬ LookupHolds rows) :
    (univ.filter fun gamma : Fp3Field => (∃ key ∈ lookupKeys rows, gamma = fingerprint key) ∨
      lookupHarmonic rows fingerprint gamma = 0).card ≤ 2 * (lookupKeys rows).card := by
  have hne := fun hz => hbad (lookupHolds_of_numerator_eq_zero rows fingerprint hinj hz)
  let poles := (lookupKeys rows).image fingerprint
  let roots := univ.filter fun x : Fp3Field => (lookupNumerator rows fingerprint).eval x = 0
  have hs : (univ.filter fun gamma : Fp3Field => (∃ key ∈ lookupKeys rows, gamma = fingerprint key) ∨
      lookupHarmonic rows fingerprint gamma = 0) ⊆ poles ∪ roots := by
    intro gamma hg
    rw [mem_filter] at hg
    by_cases h : gamma ∈ poles
    · exact mem_union_left _ h
    · have hnp : ∀ key ∈ lookupKeys rows, gamma ≠ fingerprint key :=
        fun key hk he => h (mem_image.mpr ⟨key, hk, he.symm⟩)
      have hh := hg.2.resolve_left (by rintro ⟨key, hk, he⟩; exact hnp key hk he)
      exact mem_union_right _ (mem_filter.mpr ⟨mem_univ _, by
        rw [lookupNumerator_eval_nonpole rows fingerprint gamma hnp, hh, mul_zero]⟩)
  have hroot : roots.card ≤ (lookupKeys rows).card :=
    (fp3_poly_root_card_le _ hne).trans (lookupNumerator_degree rows fingerprint)
  have hpol : poles.card ≤ (lookupKeys rows).card := card_image_le
  simpa [two_mul] using (card_le_card hs).trans ((card_union_le _ _).trans (Nat.add_le_add hpol hroot))

/-- Matches the verifier's `tid + Σᵢ β^(i+1) colᵢ` compression. -/
noncomputable def tupleFingerprint (β : Fp3Field) (key : LookupKey) : Fp3Field :=
  (key.1 : Fp3Field) + (key.2.zipIdx.map fun (x, i) => β ^ (i+1) * x).sum

/-- The initial unbatched algebraic claims, before evaluating equality selectors and tuple
fingerprints at their random challenges. -/
def InitialClaims (d : CircuitDesc) (pubIn : PublicInputs) (ch : List (List Fp3))
    (w : Witness) : Prop :=
  (∀ sc ∈ d.sumchecks, ∀ a ∈ sc.constraints, ∀ j < 2 ^ sc.vars,
    constraintSum w sc ch pubIn (cubePoint sc.vars j) a = 0) ∧
  ∀ b ∈ d.batches, ∃ β, let rows := lookupRows w b ch pubIn
    Set.InjOn (tupleFingerprint β) (lookupKeys rows : Set LookupKey) ∧
      lookupNumerator rows (tupleFingerprint β) = 0

/-- Initial claims imply the concrete descriptor relation. Connecting verifier rounds to these
unbatched claims requires soundness of the transcript reductions. -/
theorem ir_correspondence {d : CircuitDesc} {p : PublicInputs} {ch : List (List Fp3)} {w : Witness}
    (h : InitialClaims d p ch w) : WeldedInference d p ch w := by
  refine ⟨h.1, ?_⟩
  intro b hb
  obtain ⟨β, hinj, hz⟩ := h.2 b hb
  exact lookupHolds_of_numerator_eq_zero _ (tupleFingerprint β) hinj hz

section ReedSolomon

variable {ι : Type*} [Fintype ι]

open Classical in
/-- Number of differing evaluations between a word and a Reed–Solomon codeword. -/
noncomputable def rsDistance (points word : ι → Fp3Field) (p : Polynomial Fp3Field) : ℕ :=
  (univ.filter fun i => word i ≠ p.eval (points i)).card

open Classical in
/-- Actual uniqueness at rate 1/8, including the boundary 7/16. Two close polynomials
would agree on at least `k` distinct domain points, contradicting their degree bound. -/
theorem rs_unique_rate_eighth (points word : ι → Fp3Field)
    (hinj : Function.Injective points) {dim : ℕ} (hsize : Fintype.card ι = 8 * dim)
    {p q : Polynomial Fp3Field} (hp : p.natDegree < dim) (hq : q.natDegree < dim)
    (hdp : 16 * rsDistance points word p ≤ 7 * Fintype.card ι)
    (hdq : 16 * rsDistance points word q ≤ 7 * Fintype.card ι) : p = q := by
  by_contra hne
  let good : Finset ι := univ.filter fun i => p.eval (points i) = q.eval (points i)
  let badP : Finset ι := univ.filter fun i => word i ≠ p.eval (points i)
  let badQ : Finset ι := univ.filter fun i => word i ≠ q.eval (points i)
  have hcover : (univ : Finset ι) ⊆ good ∪ (badP ∪ badQ) := by
    intro i _
    by_cases hP : word i = p.eval (points i)
    · by_cases hQ : word i = q.eval (points i)
      · exact mem_union_left _ (mem_filter.mpr ⟨mem_univ _, hP.symm.trans hQ⟩)
      · exact mem_union_right _ (mem_union_right _ (mem_filter.mpr ⟨mem_univ _, hQ⟩))
    · exact mem_union_right _ (mem_union_left _ (mem_filter.mpr ⟨mem_univ _, hP⟩))
  have hcnt := (card_le_card hcover).trans ((card_union_le good (badP ∪ badQ)).trans
    (Nat.add_le_add_left (card_union_le badP badQ) _))
  rw [card_univ] at hcnt
  change 16 * badP.card ≤ _ at hdp
  change 16 * badQ.card ≤ _ at hdq
  have hgood : dim ≤ good.card := by omega
  have hroots : good.image points ⊆ univ.filter (fun x => (p - q).eval x = 0) := by
    intro x hx
    obtain ⟨i, hi, rfl⟩ := mem_image.mp hx
    exact mem_filter.mpr ⟨mem_univ _, by rw [eval_sub, (mem_filter.mp hi).2, sub_self]⟩
  have hroot := (card_le_card hroots).trans
    ((fp3_poly_root_card_le (p - q) (sub_ne_zero.mpr hne)).trans (natDegree_sub_le _ _))
  rw [card_image_of_injective _ hinj] at hroot
  omega

/-- The rate-1/8 uniqueness theorem on the verifier's native initial root-of-unity domain. -/
theorem rs_group_unique (n : Nat) (hn : n ≤ 28) (word : Fin (2 ^ (n+3)) → Fp3Field)
    {p q : Polynomial Fp3Field} (hp : p.natDegree < 2 ^ n) (hq : q.natDegree < 2 ^ n)
    (hdp : 16 * rsDistance (fun i : Fin (2 ^ (n+3)) =>
      fpEmbed (foldDomainPoint ⟨n, 128⟩ 0 i)) word p ≤ 7 * 2 ^ (n+3))
    (hdq : 16 * rsDistance (fun i : Fin (2 ^ (n+3)) =>
      fpEmbed (foldDomainPoint ⟨n, 128⟩ 0 i)) word q ≤ 7 * 2 ^ (n+3)) : p = q := by
  let lay : Rel3Layout := ⟨n, 128⟩
  have hlen : 4 * lay.quarterAt 0 = 2 ^ (n+3) := by
    have h := lay.quarterAt_mul 0 (by dsimp [lay]; omega)
    rw [lay.codeLen_eq, pow_zero, one_mul, mul_comm] at h
    exact h
  refine rs_unique_rate_eighth (fun i : Fin (2 ^ (n+3)) => fpEmbed (foldDomainPoint lay 0 i))
    word (fun a b he => ?_) (by rw [Fintype.card_fin, pow_add]; ring) hp hq ?_ ?_
  · apply Fin.ext
    exact foldDomainPoint_injOn lay 0 hn (by dsimp [lay]; omega)
      (by simpa only [Set.mem_Iio, hlen] using a.isLt)
      (by simpa only [Set.mem_Iio, hlen] using b.isLt) (fpEmbed.injective he)
  · simpa [lay] using hdp
  · simpa [lay] using hdq

open Classical in
/-- Fixed terminal path test with density at most 9/16. Independent uniform query indices
give the exact Cartesian-power count and the STANDARD query budget. -/
theorem terminal_query_miss (passes : Finset ι)
    (hd : 16 * passes.card ≤ 9 * Fintype.card ι) {Q : ℕ} (hQ : 128 ≤ Q) :
    ((univ.filter fun qs : Fin Q → ι => ∀ j, qs j ∈ passes).card : ℝ)
      ≤ (2 ^ 106)⁻¹ * (Fintype.card ι : ℝ) ^ Q := by
  have he : (univ.filter fun qs : Fin Q → ι => ∀ j, qs j ∈ passes).card =
      passes.card ^ Q := by
    have e : ↥(univ.filter fun qs : Fin Q → ι => ∀ j, qs j ∈ passes) ≃ (Fin Q → ↥passes) :=
      { toFun := fun qs j => ⟨qs.val j, ((mem_filter.mp qs.property).2 j)⟩
        invFun := fun f => ⟨fun j => (f j).val, mem_filter.mpr ⟨mem_univ _, fun j => (f j).property⟩⟩
        left_inv := fun qs => Subtype.ext rfl
        right_inv := fun f => funext fun j => Subtype.ext rfl }
    calc _ = Fintype.card ↥(univ.filter fun qs : Fin Q → ι => ∀ j, qs j ∈ passes) :=
          (Fintype.card_coe _).symm
      _ = Fintype.card (Fin Q → ↥passes) := Fintype.card_congr e
      _ = _ := by simp
  have h := (Nat.cast_le (α := ℝ)).mpr hd
  push_cast at h
  have h' : (passes.card : ℝ) ≤ 9 / 16 * (Fintype.card ι : ℝ) := by linarith
  rw [he, Nat.cast_pow]
  exact (pow_le_pow_left₀ (by positivity) h' Q).trans
    (by rw [mul_pow]; exact mul_le_mul_of_nonneg_right (rel2_query_miss_le hQ) (by positivity))

open Classical in
/-- At the final constant layer, if no constant both matches the target and agrees on more
than 9/16 of the original paths, accepted query vectors have mass at most 2^-106.
`prefixPasses` records the original indices surviving all previous path checks. -/
theorem pcs_constant_final_escape (prefixPasses : Finset ι) (v : ι → Fp3Field)
    (eqFactor target final : Fp3Field) (hcheck : final * eqFactor = target)
    (hdoomed : ∀ c, c * eqFactor = target →
      16 * (prefixPasses.filter fun i => v i = c).card ≤ 9 * Fintype.card ι)
    {Q : ℕ} (hQ : 128 ≤ Q) :
    ((univ.filter fun qs : Fin Q → ι =>
      ∀ j, qs j ∈ prefixPasses.filter (fun i => v i = final)).card : ℝ)
      ≤ (2 ^ 106)⁻¹ * (Fintype.card ι : ℝ) ^ Q :=
  terminal_query_miss _ (hdoomed final hcheck) hQ

end ReedSolomon

/-- Möbius transform from the Boolean evaluations to multilinear coefficients, with
variables in little-endian order. -/
def mobiusCell : Nat → (Nat → Fp3) → Nat → Fp3
  | 0, values, _ => values 0
  | n + 1, values, i =>
    let half := 2 ^ n
    if i < half then mobiusCell n values i
    else mobiusCell n (fun j => (values (j + half)).sub (values j)) (i - half)

/-- The polynomial encoded by a group. The exponents flatten multilinear coefficients
in little-endian variable order. -/
noncomputable def groupPolynomial (n : Nat) (values : Nat → Fp3) : Polynomial Fp3Field :=
  ∑ i ∈ range (2 ^ n), C (mobiusCell n values i).toField * X ^ i

theorem groupPolynomial_degree (n : Nat) (values : Nat → Fp3) :
    (groupPolynomial n values).natDegree < 2 ^ n := by
  apply Nat.lt_of_le_pred
  · exact Nat.two_pow_pos n
  unfold groupPolynomial
  refine Polynomial.natDegree_sum_le_of_forall_le _ _ fun i hi => ?_
  refine (natDegree_C_mul_le _ _).trans ?_
  simpa using Nat.le_pred_of_lt (mem_range.mp hi)

/-- The rate-1/8 code evaluates the flattened polynomial on the native initial subgroup. -/
noncomputable def groupCode (n : Nat) (values : Nat → Fp3) (i : Nat) : Fp3Field :=
  (groupPolynomial n values).eval (fpEmbed (foldDomainPoint ⟨n, 128⟩ 0 i))

/-- Merkle root of the coset-four word, in the checker's slot order. -/
def groupWordRoot (O : Rel3Oracles) (n : Nat) (word : Nat → Fp3) : Bytes :=
  let quarter := 2 ^ (n+1)
  let leaf := fun i => merkleLeaf O
    ([word i, word (i+quarter), word (i+2*quarter), word (i+3*quarter)].flatMap encodeFp3Bytes)
  merkle (n+1) leaf 0
where
  merkle : Nat → (Nat → Bytes) → Nat → Bytes
    | 0, leaf, i => leaf i
    | dep+1, leaf, i => merkleNode O (merkle dep leaf (2*i)) (merkle dep leaf (2*i+1))

/-- A decoder certificate for the actual committed words. The root is recomputed on the
authenticated word. The witness cells encode a codeword within radius 7/16 of that word. -/
structure Opening where
  cells : Witness
  words : Nat → Nat → Fp3

open Classical in
def Opening.Binds (w : Opening) (O : Rel3Oracles) (d : CircuitDesc) (roots : List Bytes) : Prop :=
  ∀ i : Fin d.groups.length,
    let n := d.groups[i]
    roots[i.val]? = some (groupWordRoot O n (w.words i)) ∧
    (∀ j < 2 ^ n, (w.cells i j).Canonical) ∧
    (∀ j < 2 ^ (n+3), (w.words i j).Canonical) ∧
    16 * (univ.filter fun j : Fin (2 ^ (n+3)) =>
      (w.words i j).toField ≠ groupCode n (w.cells i) j).card ≤ 7 * 2 ^ (n+3)

/-- For a fixed authenticated word, proximity certificates at the native size determine
one decoded polynomial. Obtaining the complete authenticated word is a separate premise. -/
theorem Opening.decoder_unique {w w' : Opening} {O : Rel3Oracles} {d : CircuitDesc}
    {roots : List Bytes} (h : w.Binds O d roots) (h' : w'.Binds O d roots)
    (i : Fin d.groups.length) (hn : d.groups[i] ≤ 28) (hword : w.words i = w'.words i) :
    groupPolynomial d.groups[i] (w.cells i) = groupPolynomial d.groups[i] (w'.cells i) := by
  apply rs_group_unique d.groups[i] hn (fun j => (w.words i j).toField)
    (groupPolynomial_degree _ _) (groupPolynomial_degree _ _)
  · exact (h i).2.2.2
  · simpa only [hword] using (h' i).2.2.2

/-- Read precisely the group roots and phase challenges used by the typed body verifier. -/
def statementInputs (O : Rel3Oracles) (d : CircuitDesc) (header rawPub : Bytes) (s : VState) :
    Except RejectCode (List Bytes × List (List Fp3)) := do
  let (circuit, c0) ← take 32 s.cur
  let (stmt, c1) ← take 32 c0
  let (roots, _) ← readN d.groups.length (take 32) c1
  pure (roots, (phaseSchedule O d.phases roots (preludeAbsorb O d header circuit stmt rawPub s.tr)).1)

theorem BodySpec.statementInputs_ok {O : Rel3Oracles} {d : CircuitDesc}
    {header rawPub : Bytes} {p : PublicInputs} {s s' : VState}
    (h : BodySpec O d header rawPub p s s') :
    ∃ roots ch, statementInputs O d header rawPub s = .ok (roots, ch) := by
  obtain ⟨circuit, c0, hc, stmt, c1, hs, roots, c2, hr, _⟩ := h
  refine ⟨roots, (phaseSchedule O d.phases roots
    (preludeAbsorb O d header circuit stmt rawPub s.tr)).1, ?_⟩
  unfold statementInputs
  rw [hc]
  change (take 32 c0 >>= _) = _
  rw [hs]
  change (readN d.groups.length (take 32) c1 >>= _) = _
  rw [hr]
  rfl

/-- Inputs hashed by the wire's coset authentication path, in leaf-to-root order. -/
def merklePathFrames (O : Rel3Oracles) (pos : Nat) (raw : Bytes) (path : List Bytes) :
    List ByteArray :=
  ofBytes (0 :: raw) :: go (merkleLeaf O raw) pos path
where
  go (node : Bytes) (i : Nat) : List Bytes → List ByteArray
    | [] => []
    | sib :: rest =>
      let frame := if i % 2 = 1 then 1 :: (sib ++ node) else 1 :: (node ++ sib)
      ofBytes frame :: go (toBytes (O.hMerkle (ofBytes frame))) (i / 2) rest

private theorem merklePath_binding_aux (O : Rel3Oracles) {left right : ByteArray}
    {i : Nat} {xs ys : List Bytes} (hlen : xs.length = ys.length)
    (hw : ∀ input, (O.hMerkle input).size = 32)
    (hx : ∀ x ∈ xs, x.length = 32) (hy : ∀ y ∈ ys, y.length = 32)
    (hinj : Set.InjOn O.hMerkle
      ((left :: merklePathFrames.go O (toBytes (O.hMerkle left)) i xs) ++
        (right :: merklePathFrames.go O (toBytes (O.hMerkle right)) i ys) :
        List ByteArray).toFinset)
    (heq : cosetRoot O (toBytes (O.hMerkle left)) i xs =
      cosetRoot O (toBytes (O.hMerkle right)) i ys) : left = right := by
  classical
  induction xs generalizing ys left right i with
  | nil =>
    have : ys = [] := List.length_eq_zero_iff.mp (by simpa using hlen.symm)
    subst ys
    exact hinj (by simp) (by simp) (toBytes_injective heq)
  | cons x xs ih =>
    cases ys with
    | nil => simp at hlen
    | cons y ys =>
      let a := toBytes (O.hMerkle left)
      let b := toBytes (O.hMerkle right)
      have hal : a.length = 32 := (toBytes_length _).trans (hw _)
      have hbl : b.length = 32 := (toBytes_length _).trans (hw _)
      have hxl := hx x (by simp)
      have hyl := hy y (by simp)
      let lx := if i % 2 = 1 then 1 :: (x ++ a) else 1 :: (a ++ x)
      let ly := if i % 2 = 1 then 1 :: (y ++ b) else 1 :: (b ++ y)
      have hpos : ∀ v, v ∈ (ofBytes lx ::
            merklePathFrames.go O (toBytes (O.hMerkle (ofBytes lx))) (i / 2) xs) ++
          (ofBytes ly :: merklePathFrames.go O (toBytes (O.hMerkle (ofBytes ly))) (i / 2) ys) →
          v ∈ (left :: merklePathFrames.go O a i (x :: xs)) ++
            (right :: merklePathFrames.go O b i (y :: ys)) := by
        intro v hv
        simp only [merklePathFrames.go, List.mem_append, List.mem_cons] at hv ⊢
        tauto
      have hframe : ofBytes lx = ofBytes ly := by
        refine ih (i := i / 2) (ys := ys) (by simpa using hlen)
          (fun v hv => hx v (List.mem_cons_of_mem _ hv))
          (fun v hv => hy v (List.mem_cons_of_mem _ hv)) ?_ ?_
        · intro v hv u hu h
          exact hinj (List.mem_toFinset.mpr (hpos _ (List.mem_toFinset.mp hv)))
            (List.mem_toFinset.mpr (hpos _ (List.mem_toFinset.mp hu))) h
        · by_cases hi : i % 2 = 1 <;> simpa [cosetRoot, merkleNode, lx, ly, a, b, hi] using heq
      have hab : a = b := by
        have hf : lx = ly := by simpa only [toBytes_ofBytes] using congrArg toBytes hframe
        by_cases hi : i % 2 = 1
        · have hh : x ++ a = y ++ b := by simpa [lx, ly, hi] using hf
          simpa only [List.drop_left' hxl, List.drop_left' hyl] using congrArg (List.drop 32) hh
        · have hh : a ++ x = b ++ y := by simpa [lx, ly, hi] using hf
          simpa only [List.take_left' hal, List.take_left' hbl] using congrArg (List.take 32) hh
      exact hinj (by simp) (by simp) (toBytes_injective hab)

/-- Two different authenticated cosets at the same index and depth expose a collision among the
actual hash inputs of the two openings. The 32-byte conditions are those of the wire checker. -/
theorem merkle_opening_collision (O : Rel3Oracles) {raw raw' : Bytes} {i : Nat}
    {path path' : List Bytes} (hlen : path.length = path'.length)
    (hw : ∀ input, (O.hMerkle input).size = 32)
    (hx : ∀ x ∈ path, x.length = 32) (hy : ∀ x ∈ path', x.length = 32)
    (heq : cosetRoot O (merkleLeaf O raw) i path =
      cosetRoot O (merkleLeaf O raw') i path') (hne : raw ≠ raw') :
    ∃ x ∈ merklePathFrames O i raw path ++ merklePathFrames O i raw' path',
      ∃ y ∈ merklePathFrames O i raw path ++ merklePathFrames O i raw' path',
        x ≠ y ∧ O.hMerkle x = O.hMerkle y := by
  classical
  by_contra hc
  have hi : Set.InjOn O.hMerkle
      ((merklePathFrames O i raw path ++ merklePathFrames O i raw' path').toFinset :
        Set ByteArray) := by
    intro x hx y hy hxy
    by_contra hn
    exact hc ⟨x, List.mem_toFinset.mp hx, y, List.mem_toFinset.mp hy, hn, hxy⟩
  have he := merklePath_binding_aux O hlen hw hx hy hi heq
  exact hne (by simpa only [toBytes_ofBytes, List.cons.injEq, true_and] using congrArg toBytes he)

open Classical in
/-- Birthday bound for the outputs of distinct first oracle queries. Query scheduling may be
adaptive because each new answer is a fresh coordinate. The bound counts at most `n^2` pairs. -/
theorem rom_fresh_collision_card_le {H : Type*} [Fintype H] {n : ℕ} :
    (univ.filter fun a : Fin n → H => ∃ i j : Fin n, i < j ∧ a i = a j).card *
        Fintype.card H ≤ n * n * Fintype.card H ^ n := by
  let seen := fun (j : Fin n) (a : Fin n → H) =>
    (univ.filter fun i : Fin n => i < j).image a
  have hlazy : ∀ j a x, seen j (Function.update a j x) = seen j a := by
    intro j a x
    apply Finset.image_congr
    intro i hi
    exact Function.update_of_ne (ne_of_lt (mem_filter.mp hi).2) x a
  have hsize : ∀ j a, (seen j a).card ≤ n := by
    intro j a
    exact card_image_le.trans ((card_filter_le _ _).trans (by simp))
  have h := sumcheck_bad_challenges seen n hlazy hsize
  refine (Nat.mul_le_mul_right _ (card_le_card ?_)).trans h
  intro a ha
  obtain ⟨i, j, hij, he⟩ := (mem_filter.mp ha).2
  exact mem_filter.mpr ⟨mem_univ _, j, mem_image.mpr ⟨i, mem_filter.mpr ⟨mem_univ _, hij⟩, he⟩⟩

end FlashProveNext.Rel2

#print axioms FlashProveNext.Rel2.lookupHolds_of_numerator_eq_zero
#print axioms FlashProveNext.Rel2.ir_correspondence
#print axioms FlashProveNext.Rel2.merkle_opening_collision
#print axioms FlashProveNext.Rel2.rs_unique_rate_eighth
#print axioms FlashProveNext.Rel2.terminal_query_miss
#print axioms FlashProveNext.Rel2.BodySpec.statementInputs_ok
#print axioms FlashProveNext.Rel2.lookupNumerator_degree
#print axioms FlashProveNext.Rel2.lookupNumerator_eval_nonpole
#print axioms FlashProveNext.Rel2.lookup_gamma_escape
#print axioms FlashProveNext.Rel2.pcs_constant_final_escape
#print axioms FlashProveNext.Rel2.viewVals_eq_of_claims
#print axioms FlashProveNext.Rel2.sumcheck_terminal_of_openings
#print axioms FlashProveNext.Rel2.zerocheck_row
#print axioms FlashProveNext.Rel2.rs_group_unique
#print axioms FlashProveNext.Rel2.rom_fresh_collision_card_le
#print axioms FlashProveNext.Rel2.groupPolynomial_degree
#print axioms FlashProveNext.Rel2.Opening.decoder_unique
