/-
Composition of the Relation-2 commitment log, native word layout and wire
round predicates. Coverage of the commitment log is an explicit premise.
-/
import FlashProveNext.Fpn2Rel2Analysis

set_option autoImplicit false

namespace FlashProveNext.Rel2

open Finset Polynomial

/-- A complete reverse traversal of the commitment-time Merkle query log.
Each node uses the actual wire frame, and each leaf is decoded canonically.
An opaque sibling digest is insufficient to build this tree. -/
inductive LoggedCosetTree (O : Rel3Oracles) (log : Finset ByteArray) : Nat → Bytes → Type where
  | leaf (v : F3x4) (canonical : f3x4Canonical v)
      (recorded : ofBytes (0 :: Codec.fp3x4.enc v) ∈ log) :
      LoggedCosetTree O log 0 (merkleLeaf O (Codec.fp3x4.enc v))
  | node {dep : Nat} {l r : Bytes}
      (left : LoggedCosetTree O log dep l) (right : LoggedCosetTree O log dep r)
      (recorded : ofBytes (1 :: (l ++ r)) ∈ log) :
      LoggedCosetTree O log (dep + 1) (merkleNode O l r)

def LoggedCosetTree.coset {O : Rel3Oracles} {log : Finset ByteArray}
    {dep : Nat} {root : Bytes} (tree : LoggedCosetTree O log dep root) (i : Nat) : F3x4 :=
  match tree with
  | .leaf v _ _ => v
  | .node (dep := d) l r _ =>
    if i < 2^d then l.coset i else r.coset (i - 2^d)

theorem LoggedCosetTree.canonical {O : Rel3Oracles} {log : Finset ByteArray}
    {dep : Nat} {root : Bytes} (tree : LoggedCosetTree O log dep root) (i : Nat) :
    f3x4Canonical (tree.coset i) := by
  induction tree generalizing i with
  | leaf v hv _ => exact hv
  | node l r _ ihl ihr =>
    simp only [LoggedCosetTree.coset]
    split
    · exact ihl _
    · exact ihr _

private theorem LoggedCosetTree.recompute {O : Rel3Oracles} {log : Finset ByteArray}
    {dep : Nat} {root : Bytes} (tree : LoggedCosetTree O log dep root)
    (leaf : Nat → Bytes) (i : Nat)
    (h : ∀ j < 2^dep, leaf (i * 2^dep + j) = merkleLeaf O (Codec.fp3x4.enc (tree.coset j))) :
    groupWordRoot.merkle O dep leaf i = root := by
  induction tree generalizing i with
  | leaf v _ _ => simpa [groupWordRoot.merkle, LoggedCosetTree.coset] using h 0 (by decide)
  | @node d l r left right _ ihl ihr =>
    simp only [groupWordRoot.merkle]
    congr 1
    · apply ihl
      intro j hj
      simpa [pow_succ, mul_assoc, mul_comm, mul_left_comm, LoggedCosetTree.coset, hj]
        using h j (by rw [pow_succ]; omega)
    · apply ihr
      intro j hj
      have hidx : (2*i+1) * 2^d + j = i * 2^(d+1) + (2^d+j) := by rw [pow_succ]; ring
      rw [hidx, h _ (by rw [pow_succ]; omega)]
      simp [LoggedCosetTree.coset, show ¬ 2^d + j < 2^d by omega]

/-- Flatten the reconstructed cosets into the native RS word. The four coset
slots have indices `i + s * 2^(n+1)` in this word. -/
def LoggedCosetTree.word {O : Rel3Oracles} {log : Finset ByteArray} {n : Nat}
    {root : Bytes} (tree : LoggedCosetTree O log (n+1) root) (j : Nat) : Fp3 :=
  sel4 (tree.coset (j % 2^(n+1))) (j / 2^(n+1))

private theorem LoggedCosetTree.word_slot {O : Rel3Oracles} {log : Finset ByteArray} {n : Nat}
    {root : Bytes} (tree : LoggedCosetTree O log (n+1) root) {i : Nat}
    (hi : i < 2^(n+1)) (s : Nat) :
    tree.word (i + s * 2^(n+1)) = sel4 (tree.coset i) s := by
  rw [LoggedCosetTree.word, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi,
    Nat.add_mul_div_right _ _ (by positivity), Nat.div_eq_of_lt hi, zero_add]

/-- Reconstruction from a complete log recomputes the root using the verifier's
coset ordering and the same internal hash frames. -/
theorem LoggedCosetTree.word_root {O : Rel3Oracles} {log : Finset ByteArray} {n : Nat}
    {root : Bytes} (tree : LoggedCosetTree O log (n+1) root) :
    groupWordRoot O n tree.word = root := by
  unfold groupWordRoot
  apply tree.recompute
  intro j hj
  simp only [zero_mul, zero_add]
  have h0 : tree.word j = sel4 (tree.coset j) 0 := by simpa using tree.word_slot hj 0
  have h1 : tree.word (j + 2^(n+1)) = sel4 (tree.coset j) 1 := by simpa using tree.word_slot hj 1
  rw [h0, h1, tree.word_slot hj 2, tree.word_slot hj 3]
  simp [sel4, Codec.fp3x4, Codec.fp3x3, Codec.pair, encodeFp3Bytes]

/-- Every cell of the reconstructed word is canonical. -/
theorem LoggedCosetTree.word_canonical {O : Rel3Oracles} {log : Finset ByteArray} {n : Nat}
    {root : Bytes} (tree : LoggedCosetTree O log (n+1) root) (j : Nat) :
    (tree.word j).Canonical := by
  unfold LoggedCosetTree.word
  have h := tree.canonical (j % 2^(n+1))
  generalize tree.coset (j % 2^(n+1)) = v at *
  rcases h with ⟨h0, h1, h2, h3⟩
  rcases j / 2^(n+1) with _ | _ | _ | k
  · exact h0
  · exact h1
  · exact h2
  · exact h3

/-- The word selected by reverse traversal, with a total default for incomplete logs.
Completeness is used before making any claim about the result. -/
noncomputable def recoverGroupWord (O : Rel3Oracles) (log : Finset ByteArray) (n : Nat)
    (root : Bytes) : Nat → Fp3 := by
  classical
  exact if h : Nonempty (LoggedCosetTree O log (n+1) root) then
    (Classical.choice h).word else fun _ => Fp3.zero

/-- The exact RS proximity condition in `Opening.Binds`. -/
def NearGroup (n : Nat) (word cells : Nat → Fp3) : Prop :=
  (∀ j < 2^n, (cells j).Canonical) ∧
  16 * rsDistance (fun i : Fin (2^(n+3)) => fpEmbed (foldDomainPoint ⟨n, 128⟩ 0 i))
    (fun i => (word i).toField) (groupPolynomial n cells) ≤ 7 * 2^(n+3)

/-- Combine logged reconstruction and RS decoding into the opening used by the
descriptor semantics. Existence of an RS neighbour is supplied separately. -/
theorem opening_binds_of_logged_decoding {O : Rel3Oracles} {d : CircuitDesc}
    {roots : List Bytes} {log : Finset ByteArray} {w : Opening}
    (h : ∀ i : Fin d.groups.length, ∃ root, roots[i.val]? = some root ∧
      Nonempty (LoggedCosetTree O log (d.groups[i]+1) root) ∧
      w.words i = recoverGroupWord O log d.groups[i] root ∧
      NearGroup d.groups[i] (w.words i) (w.cells i)) :
    w.Binds O d roots := by
  intro i
  obtain ⟨root, hroot, htree, hword, hnear⟩ := h i
  rw [hword] at hnear ⊢
  rw [recoverGroupWord, dif_pos htree] at hnear ⊢
  exact ⟨hroot.trans (congrArg some (Classical.choice htree).word_root.symm),
    hnear.1, fun j _ => (Classical.choice htree).word_canonical j, hnear.2⟩

section RoundComposition

/-- An honest partial-sum interpretation of a wire round. It specifies both
endpoints of the sumcheck recursion for the challenge prefix already read. -/
structure PartialSumModel (n degree : Nat) where
  value : List Fp3 → Fp3Field
  polynomial : List Fp3 → Polynomial Fp3Field
  degree_le : ∀ pre, pre.length < n → (polynomial pre).natDegree ≤ degree
  split_sum : ∀ pre, pre.length < n →
    value pre = (polynomial pre).eval 0 + (polynomial pre).eval 1
  extend : ∀ pre, pre.length < n → ∀ r, value (pre ++ [r]) = (polynomial pre).eval r.toField

/-- The first false-to-true step records its actual transcript state, read
message and challenge. Its escape set depends on the verifier message and
the honest polynomial at the prefix. -/
def WireRoundEscape (O : Rel3Oracles) {n degree : Nat} (M : PartialSumModel n degree)
    (steps : List Nat) (initial : Fp3 × List Fp3) (s0 : VState)
    (out : Fp3 × List Fp3) (sf : VState) : Prop :=
  ∃ (pre : List Nat) (i : Nat) (suffix : List Nat)
    (acc : Fp3 × List Fp3) (s : VState) (vr : Fp3 × Fp3) (s' : VState) (vs : List Fp3),
    steps = pre ++ i :: suffix ∧
    Iter (RoundsStep O degree) pre initial s0 acc s ∧
    RoundSpec O degree acc.1 s vr s' ∧
    Iter (RoundsStep O degree) suffix (vr.1, acc.2 ++ [vr.2]) s' out sf ∧
    acc.2.length < n ∧ readN (degree+1) field s.cur = .ok (vs, s'.cur) ∧
    let p := roundPoly vs - M.polynomial acc.2
    p ≠ 0 ∧ p.natDegree ≤ degree ∧ p.eval vr.2.toField = 0

private theorem rounds_iter_escape {O : Rel3Oracles} {n degree : Nat} (M : PartialSumModel n degree)
    (hd : 1 ≤ degree) (hp : degree+1 ≤ goldilocks)
    {steps : List Nat} {acc out : Fp3 × List Fp3} {s s' : VState}
    (h : Iter (RoundsStep O degree) steps acc s out s')
    (hlen : acc.2.length + steps.length ≤ n)
    (hfalse : acc.1.toField ≠ M.value acc.2) (htrue : out.1.toField = M.value out.2) :
    WireRoundEscape O M steps acc s out s' := by
  induction h with
  | nil b s => exact (hfalse htrue).elim
  | cons a steps acc s next mid out s' hstep hrest ih =>
    obtain ⟨vr, hr, rfl⟩ := hstep
    have hpre : acc.2.length < n := by simp only [List.length_cons] at hlen; omega
    by_cases hn : vr.1.toField = M.value (acc.2 ++ [vr.2])
    · obtain ⟨vs, hv, hne, hdeg, _, he⟩ := rel2_round_false_to_true hr hd hp
        (M.polynomial acc.2) (M.degree_le _ hpre) (by rwa [← M.split_sum _ hpre])
      exact ⟨[], a, steps, acc, s, vr, mid, vs, rfl, .nil _ _, hr, hrest, hpre, hv,
        hne, hdeg, he (by rwa [M.extend _ hpre] at hn)⟩
    · have hlen' : (acc.2 ++ [vr.2]).length + steps.length ≤ n := by
        simp only [List.length_cons, List.length_nil, List.length_append] at hlen ⊢
        omega
      obtain ⟨pre, i, suffix, acc', cur, vr', cur', vs, hsplit, hprefix, hround, hsuffix, hesc⟩ :=
        ih hlen' hn htrue
      exact ⟨a :: pre, i, suffix, acc', cur, vr', cur', vs, congrArg (a :: ·) hsplit,
        .cons _ _ _ _ _ _ _ _ ⟨vr, hr, rfl⟩ hprefix, hround, hsuffix, hesc⟩

/-- A full list of accepted wire rounds can turn a false starting sum into
a true terminal evaluation only by hitting a root of an actual round's
nonzero discrepancy polynomial. The same wire loop is used by ordinary
sumchecks, the masked GKR layers and PCS Step A. -/
theorem RoundsSpec.escape_of_false_start {O : Rel3Oracles} {n degree : Nat} {start : Fp3}
    {s s' : VState} {out : Fp3 × List Fp3} (h : RoundsSpec O n degree start s out s')
    (M : PartialSumModel n degree) (hd : 1 ≤ degree) (hp : degree+1 ≤ goldilocks)
    (hfalse : start.toField ≠ M.value []) (htrue : out.1.toField = M.value out.2) :
    WireRoundEscape O M (List.range n) (start, []) s out s' :=
  rounds_iter_escape M hd hp h (by simp) hfalse htrue

end RoundComposition

section PCSComposition

/-- Exact codeword agreement of the authenticated cosets of a wire chain.
The predicate is imposed on the actual roots and challenges read by that chain. -/
def ChainLayersExact (O : Rel3Oracles) (n q : Nat) (injects : List Injection)
    (poly : Polynomial Fp3Field) (groups : Nat → List (Fp3Field × Polynomial Fp3Field))
    (a : ChainAcc) : Prop :=
  ∀ t < n/2, ∀ st cur, FoldStepEvaluates O n q a.roots injects t st cur
    ((groups t).foldl (fun f g => f + C g.1 * g.2) (chainPolynomial n poly groups a.rs t))

/-- On exact layers, one accepted query identifies the wire `FINAL` with the
constant of the full injected polynomial recurrence. The verifier's accompanying
weighted terminal equation then holds with that constant. -/
theorem ChainSpec.final_const_of_exact_layers {O : Rel3Oracles} {n q : Nat} {root : Bytes}
    {start : Fp3} {injects : List Injection} {ip : List Fp3} {weight : List Fp3 → Fp3}
    {s s' : VState} (h : ChainSpec O n q root start injects ip weight s s')
    (hn : n ≤ 28) (hmin : 2 ≤ n) (heven : n % 2 = 0) (hq : 0 < q)
    {iotaInv : UInt64} (hi : rel3IotaInv = some iotaInv)
    (poly : Polynomial Fp3Field) (groups : Nat → List (Fp3Field × Polynomial Fp3Field))
    (hp : poly.natDegree < 2^n)
    (hg : ∀ t < n/2, ∀ g ∈ groups t, g.2.natDegree < 2^(n-2*t))
    (hx : ∀ a mid,
      Iter (ChainRoundSpec O n injects ip) (List.range n) ⟨start, [root], [], one⟩ s a mid →
      ChainLayersExact O n q injects poly groups a) :
    ∃ a mid, Iter (ChainRoundSpec O n injects ip) (List.range n) ⟨start, [root], [], one⟩ s a mid ∧
      (chainPolynomial n poly groups a.rs (n/2)).coeff 0 * (weight a.rs).toField = a.target.toField := by
  obtain ⟨a, mid, hrounds, final, c, _, hweight, hqueries⟩ := h
  have hexact := hx a mid hrounds
  have hpoly : (atF final 0).toField = (chainPolynomial n poly groups a.rs (n/2)).coeff 0 := by
    cases q with
    | zero => omega
    | succ q =>
      simp only [squeezePositions] at hqueries
      cases hqueries with
      | cons p _ _ s0 _ s1 _ _ hfirst _ =>
        exact query_final_of_exact_layers hfirst hn hmin heven hi poly groups hp hg hexact
  refine ⟨a, mid, hrounds, ?_⟩
  rw [← hpoly, ← Fp3.toField_mul, hweight]

/-- A fold candidate prepared from the commitment-time history, together with
the inverse-coset coefficients of its discrepancy from the recovered word. -/
structure FoldCandidate (ι : Type*) where
  cosets : Finset ι
  a : ι → Fp3Field
  b : ι → Fp3Field
  c : ι → Fp3Field
  d : ι → Fp3Field

open Classical in
/-- Count challenge-pair cancellations simultaneously for every choice of
original-path weights, including weights computed after the pair. The
candidate and the committed cosets are fixed by the strict prefix. -/
theorem prefix_fold_agreement_card_le {ι : Type*} [Fintype ι] {N L : Nat}
    (prepare : (j : Fin N) → ({i : Fin N // i < j} → Fp3Field × Fp3Field) → FoldCandidate ι)
    (hsize : ∀ j pre, (prepare j pre).cosets.card ≤ L) :
    (univ.filter fun ans : Fin N → Fp3Field × Fp3Field =>
      ∃ j, let f := prepare j (fun i => ans i.val)
           let r := ans j
           ∃ w : ι → Nat,
             (∑ i ∈ f.cosets.filter (fun i => f.a i + r.1*f.b i + r.2*f.c i + r.1*r.2*f.d i = 0), w i)
               > ∑ i ∈ f.cosets.filter (fun i => f.a i = 0 ∧ f.b i = 0 ∧ f.c i = 0 ∧ f.d i = 0), w i).card
      * Fintype.card (Fp3Field × Fp3Field) ≤
    N * (2 * L * Fintype.card Fp3Field) * Fintype.card (Fp3Field × Fp3Field)^N := by
  let same := fun f : FoldCandidate ι =>
    f.cosets.filter fun i => f.a i = 0 ∧ f.b i = 0 ∧ f.c i = 0 ∧ f.d i = 0
  let foldEq := fun (f : FoldCandidate ι) (r : Fp3Field × Fp3Field) =>
    f.cosets.filter fun i => f.a i + r.1*f.b i + r.2*f.c i + r.1*r.2*f.d i = 0
  let bad := fun (j : Fin N) pre => univ.filter fun r =>
    (same (prepare j pre)).card < (foldEq (prepare j pre) r).card
  have hcount (j : Fin N) pre : (bad j pre).card ≤ 2 * L * Fintype.card Fp3Field := by
    let f := prepare j pre
    have h := weighted_fold_agreement f.cosets (fun _ => 1) f.a f.b f.c f.d
    have h' : (bad j pre).card ≤ 2 * f.cosets.card * Fintype.card Fp3Field := by
      simpa [bad, same, foldEq, f] using h
    exact h'.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (hsize j pre)))
  refine (Nat.mul_le_mul_right _ (card_le_card ?_)).trans
    (ideal_state_guess_card_le _ bad hcount)
  intro ans ha
  obtain ⟨j, w, hw⟩ := (mem_filter.mp ha).2
  let f := prepare j (fun i => ans i.val)
  let r := ans j
  have hsub : same f ⊆ foldEq f r := by
    intro i hi
    obtain ⟨hi, h0, h1, h2, h3⟩ := mem_filter.mp hi
    exact mem_filter.mpr ⟨hi, by simp [h0, h1, h2, h3]⟩
  have hlt : (same f).card < (foldEq f r).card := by
    apply card_lt_card
    refine Finset.ssubset_iff_subset_ne.mpr ⟨hsub, ?_⟩
    intro he
    change (∑ i ∈ same f, w i) < ∑ i ∈ foldEq f r, w i at hw
    rw [he] at hw
    exact (lt_irrefl _) hw
  simp only [mem_filter, mem_univ, true_and]
  exact ⟨j, by simpa [bad] using hlt⟩

end PCSComposition

section OracleReplay

/-- Replay uses the earliest recorded occurrence of each exact hash frame.
A frame absent from the query record has no cached answer. -/
noncomputable def cachedAnswer {K H : Type*} {N : Nat}
    (frames : Fin N → K) (answers : Fin N → H) (key : K) : Option H := by
  classical
  let indices := univ.filter fun j => frames j = key
  exact if h : indices.Nonempty then some (answers (indices.min' h)) else none

private theorem cachedAnswer_hit {K H : Type*} {N : Nat} (frames : Fin N → K) (a : Fin N → H)
    {key : K} {v : H} (h : cachedAnswer frames a key = some v) :
    ∃ j, frames j = key ∧ a j = v := by
  classical
  simp only [cachedAnswer] at h
  split at h
  · rename_i hm
    exact ⟨_, (mem_filter.mp (Finset.min'_mem _ hm)).2, Option.some.inj h⟩
  · contradiction

open Classical in
/-- A collision between two different cached keys or a guess of the next
unseen state is covered by the corresponding fresh-coordinate event.
The bound includes both events for an arbitrary adaptive query record.
A wire execution still has to be coupled to the cache, including misses. -/
theorem cached_oracle_failure_card_le {K H : Type*} [Fintype H] {N : Nat}
    (frames : (Fin N → H) → Fin N → K) (B : Nat)
    (guess : (j : Fin N) → ({i : Fin N // i < j} → H) → Finset H)
    (hsize : ∀ j pre, (guess j pre).card ≤ B) :
    (univ.filter fun a : Fin N → H =>
      (∃ x y v, x ≠ y ∧ cachedAnswer (frames a) a x = some v ∧
        cachedAnswer (frames a) a y = some v) ∨
      (∃ j, a j ∈ guess j (fun i => a i.val))).card * Fintype.card H ≤
    N * (N + B) * Fintype.card H^N := by
  let collision := univ.filter fun a : Fin N → H => ∃ i j : Fin N, i < j ∧ a i = a j
  let guessed := univ.filter fun a : Fin N → H => ∃ j, a j ∈ guess j (fun i => a i.val)
  have hsub : (univ.filter fun a : Fin N → H =>
      (∃ x y v, x ≠ y ∧ cachedAnswer (frames a) a x = some v ∧
        cachedAnswer (frames a) a y = some v) ∨
      (∃ j, a j ∈ guess j (fun i => a i.val))) ⊆ collision ∪ guessed := by
    intro a ha
    rcases (mem_filter.mp ha).2 with ⟨x, y, v, hn, hx, hy⟩ | hg
    · obtain ⟨i, hi, hvi⟩ := cachedAnswer_hit (frames a) a hx
      obtain ⟨j, hj, hvj⟩ := cachedAnswer_hit (frames a) a hy
      have hne : i ≠ j := fun he => hn (hi.symm.trans (he ▸ hj))
      have he : a i = a j := hvi.trans hvj.symm
      apply mem_union_left
      apply mem_filter.mpr
      rcases lt_or_gt_of_ne hne with hij | hji
      · exact ⟨mem_univ _, i, j, hij, he⟩
      · exact ⟨mem_univ _, j, i, hji, he.symm⟩
    · apply mem_union_right
      simpa only [guessed, mem_filter, mem_univ, true_and] using hg
  refine (Nat.mul_le_mul_right _ ((card_le_card hsub).trans (card_union_le _ _))).trans ?_
  rw [Nat.add_mul]
  have hc : collision.card * Fintype.card H ≤ N * N * Fintype.card H^N :=
    rom_fresh_collision_card_le
  have hg : guessed.card * Fintype.card H ≤ N * B * Fintype.card H^N :=
    ideal_state_guess_card_le B guess hsize
  simpa only [Nat.mul_add, Nat.add_mul] using Nat.add_le_add hc hg

end OracleReplay

end FlashProveNext.Rel2

#print axioms FlashProveNext.Rel2.LoggedCosetTree.canonical
#print axioms FlashProveNext.Rel2.LoggedCosetTree.word_root
#print axioms FlashProveNext.Rel2.LoggedCosetTree.word_canonical
#print axioms FlashProveNext.Rel2.opening_binds_of_logged_decoding
#print axioms FlashProveNext.Rel2.RoundsSpec.escape_of_false_start
#print axioms FlashProveNext.Rel2.ChainSpec.final_const_of_exact_layers
#print axioms FlashProveNext.Rel2.prefix_fold_agreement_card_le
#print axioms FlashProveNext.Rel2.cached_oracle_failure_card_le
