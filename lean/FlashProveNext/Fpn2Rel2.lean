/-
Executable FPN2 Relation 2 (`LLM_INFERENCE_V2`) verifier for descriptor versions 1 and 2, and its
refinement to the typed predicate `Rel2TypedVerify`. Lean core only (no Mathlib). The descriptor
digest, the Fiat–Shamir transcript hash and the Merkle hash are supplied as oracles.

1. Descriptor and public-input decoding: `decodeCircuitDesc` (`FPN2DESC`, versions 1 and 2),
   `decodePublicInputs` (`FPN2PUB\0`), `decodeCircuitDesc_sound_phases`,
   `decodeCircuitDesc_sound_bounds`.
2. The verifier, written as structural recursions over a transcript-and-cursor state monad:
   `round`, `rounds`, `checkSumcheck`, `gkrLayer`, `checkBatch`, `readCoset`, `chainRound`,
   `foldStep`, `queryCheck`, `openChain`, `checkPcs`, `phaseSchedule`, `verifyBody`,
   `verifyBytesRel2WithPublic`.
3. Relational semantics `Runs` with `runs_bind` and the primitive lemmas, and the loop relations
   `Iter` / `Collect` (`runs_iterM`, `runs_collectM`).
4. One typed specification per phase, each proved equivalent to the executable code:
   `RoundSpec`, `RoundsSpec`, `SumcheckSpec`, `GkrLayerSpec`, `BatchSpec`, `CosetSpec`,
   `ChainRoundSpec`, `InjectCosetSpec`, `FoldStepSpec`, `QuerySpec`, `ChainSpec`,
   `GroupBatchSpec`, `PcsSpec`, `BatchesSpec`, `BodySpec` (`runs_round` … `runs_verifyBody`).
5. `HeaderSpec`, `PinSpec`, `PublicSpec`, `Rel2BodyVerify`, `Rel2TypedVerify` and
   **`verifyBytesRel2WithPublic_refines_typed`** (an equivalence), with
   `verifyBytesRel2WithPublic_complete`, `verifyBytesRel2WithPublic_requires_pins`,
   `verifyBytesRel2_downgrade_resistant`, `rel2WithPublic_v2_requires_q128`,
   `verifyBytesRel2_accepted_size`, `verifyBytesRel2_injective_on_accepted`.
6. `phaseSchedule_length`, `phaseSchedule_counts`, `phaseSchedule_prefix` (commit-then-challenge
   ordering of the multi-phase schedule), `evalAst_publicHorner`, `hornerEval_append_singleton`.

Scope. The typed predicate states the checks of an accepting run as equations between values the
verifier reads and values it derives from the transcript. The claim weights and leaf equations it
mentions (`evalAst`, `batchLeaf`, `pcsExpect`, `shiftWeight`, `sparse`, `weights`, `evalLt`) and the
two decoders are the executable functions themselves; this module does not give them an
independent mathematical meaning (`Fpn2Rel2Soundness` does so for `hornerEval`, the round
polynomials and the fold). Nothing here is assumed or proved about the hash oracles. Agreement with
the Rust and Python verifiers is by construction and by `tests/check_rel2_vectors.py`, not by a
mechanized proof about those programs.
-/
import FlashProveNext.Fpn2Rel3

namespace FlashProveNext
namespace Rel2

def descVersion : Nat := 1
def descVersionV2 : Nat := 2
def minStandardQueries : Nat := 72
def minStandardQueriesV2 : Nat := 128

structure PhaseDesc where
  nGroups : Nat
  nChallenges : Nat
  deriving DecidableEq, Repr

structure Place where
  group : Nat
  offset : Nat
  bits : Nat
  deriving Repr

structure View where
  place : Place
  shift : Int
  vars : List (Nat × Nat)
  fixed : List (Nat × Nat)
  deriving Repr

inductive Ast where
  | const (v : Fp3)
  | view (i : Nat)
  | eqZc (vars : List Nat)
  | selLt (vars : List Nat) (limit : Nat) (fixed : List (Nat × Nat))
  | indexP (vars : List Nat) (scale : Fp3) (fixed : List (Nat × Nat))
  | add (a b : Ast)
  | sub (a b : Ast)
  | mul (a b : Ast)
  | scale (f : Fp3) (a : Ast)
  | challenge (phase index : Nat)
  | publicVal (index : Nat)
  | publicHorner (seqIndex phase chIndex : Nat)

structure PublicInputs where
  vals : List Nat := []
  seqs : List (List Nat) := []
  deriving Repr

structure Block where
  offset : Nat
  bits : Nat
  tid : Nat
  cols : List Ast
  num : Option Ast

structure Batch where
  height : Nat
  masks : Nat
  aux : Place
  views : List View
  blocks : List Block

structure SumcheckDesc where
  vars : Nat
  degree : Nat
  mask : Place
  views : List View
  constraints : List Ast

structure CircuitDesc where
  version : Nat
  nMax : Nat
  queries : Nat
  groups : List Nat
  phases : List PhaseDesc
  nPublicVals : Nat
  nPublicSeqs : Nat
  batches : List Batch
  sumchecks : List SumcheckDesc

structure Cursor where
  bytes : ByteArray
  offset : Nat := 0

def Cursor.remaining (c : Cursor) : Nat := c.bytes.size - c.offset

abbrev Reader := StateT Cursor (Except RejectCode)

def require (ok : Bool) (err : RejectCode := .E_NONCANONICAL) : Reader Unit :=
  unless ok do throw err

def liftExcept {α : Type} (result : Except RejectCode α) : Reader α :=
  fun c => result.map (fun v => (v, c))

def take (n : Nat) : Reader Bytes := do
  let c ← get
  require (n ≤ c.remaining) .E_LENGTH
  set { c with offset := c.offset + n }
  return toBytes (c.bytes.extract c.offset (c.offset + n))

def uint (n : Nat) : Reader Nat := leNat <$> take n

def field : Reader Fp3 := do
  decodeFp3LE (ofBytes (← take 24))

def count (width minSize : Nat) : Reader Nat := do
  let n ← uint width
  require (n * minSize ≤ (← get).remaining) .E_LENGTH
  return n

def readMany {α : Type} (n : Nat) (read : Reader α) : Reader (List α) :=
  (List.range n).mapM (fun _ => read)

def tailLength (queries : Nat) : Nat := (4 * queries + 31) / 16 * 16

private def readPlace (groups : List Nat) (queries : Nat) : Reader Place := do
  let g ← uint 2
  let o ← uint 4
  let b ← uint 1
  let some ng := groups[g]? | throw .E_NONCANONICAL
  require (b < ng && o % 2 ^ b == 0 && o + 2 ^ b ≤ 2 ^ ng - tailLength queries)
  return ⟨g, o, b⟩

private def readFixed (nv : Nat) : Reader (List (Nat × Nat)) := do
  readMany (← count 1 2) do
    let v ← uint 1
    let b ← uint 1
    require (v < nv && b ≤ 1)
    return (v, b)

private def readView (groups : List Nat) (queries nv : Nat) (forbidBoolFixed : Bool) : Reader View := do
  let place ← readPlace groups queries
  let raw ← uint 4
  let shift : Int := if raw < 2 ^ 31 then raw else (raw : Int) - 2 ^ 32
  require (shift.natAbs < 2 ^ place.bits)
  let n ← uint 1
  require (n == place.bits)
  require (2 * n ≤ (← get).remaining) .E_LENGTH
  let vars ← readMany n do
    let tag ← uint 1
    let v ← uint 1
    require ((tag == 0 && v < nv) || (tag == 1 && v ≤ 1))
    return (tag, v)
  if forbidBoolFixed then
    require (place.bits > 0 && vars.any (fun (tag, _) => tag == 0))
  return ⟨place, shift, vars, ← readFixed nv⟩

private def readPublicInputs : Reader PublicInputs := do
  require ((← take 8) == toBytes "FPN2PUB".toUTF8 ++ [0]) .E_MAGIC
  let nv ← count 2 8
  let vals ← readMany nv do
    let v ← uint 8
    require (v < goldilocksP.toNat)
    return v
  let ns ← count 2 4
  let seqs ← readMany ns do
    let ln ← count 4 8
    readMany ln do
      let v ← uint 8
      require (v < goldilocksP.toNat)
      return v
  return ⟨vals, seqs⟩

def decodePublicInputs (raw : ByteArray) : Except RejectCode PublicInputs :=
  match readPublicInputs.run ⟨raw, 0⟩ with
  | .error e => .error e
  | .ok (pi, cur) => if cur.remaining == 0 then .ok pi else .error .E_LENGTH

private def readVars (nv cap : Nat) : Reader (List Nat) := do
  let n ← uint 1
  require (n ≤ cap)
  require (n ≤ (← get).remaining) .E_LENGTH
  readMany n do
    let v ← uint 1
    require (v < nv)
    return v

private def readAst (nv views : Nat) (eqZc : Bool)
    (phases : List PhaseDesc) (nPubVals nPubSeqs : Nat) (allowV2 : Bool) : Nat → Reader Ast
  | 0 => throw .E_LENGTH
  | fuel + 1 => do
    match ← uint 1 with
    | 0 => return .const (← field)
    | 1 =>
      let i ← uint 4
      require (i < views)
      return .view i
    | 2 =>
      require eqZc
      return .eqZc (← readVars nv 255)
    | 3 => return .selLt (← readVars nv 63) (← uint 8) (← readFixed nv)
    | 4 => return .indexP (← readVars nv 63) (← field) (← readFixed nv)
    | 5 =>
      let a ← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel
      return .add a (← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel)
    | 6 =>
      let a ← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel
      return .sub a (← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel)
    | 7 =>
      let a ← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel
      return .mul a (← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel)
    | 8 => return .scale (← field) (← readAst nv views eqZc phases nPubVals nPubSeqs allowV2 fuel)
    | 9 =>
      require allowV2
      let phase ← uint 1
      let idx ← uint 2
      let some ph := phases[phase]? | throw .E_NONCANONICAL
      require (idx < ph.nChallenges)
      return .challenge phase idx
    | 10 =>
      require allowV2
      let idx ← uint 2
      require (idx < nPubVals)
      return .publicVal idx
    | 11 =>
      require allowV2
      let sIdx ← uint 2
      let phase ← uint 1
      let chIdx ← uint 2
      let some ph := phases[phase]? | throw .E_NONCANONICAL
      require (sIdx < nPubSeqs && chIdx < ph.nChallenges)
      return .publicHorner sIdx phase chIdx
    | _ => throw .E_NONCANONICAL

private def disjointBlocks (blocks : List Block) : Bool :=
  let ordered := blocks.mergeSort (fun a b => a.offset ≤ b.offset)
  (ordered.zip ordered.tail).all (fun (a, b) => a.offset + 2 ^ a.bits ≤ b.offset)

private def readDesc : Reader CircuitDesc := do
  require ((← take 8) == toBytes "FPN2DESC".toUTF8) .E_MAGIC
  let version ← uint 2
  require (version == descVersion || version == descVersionV2) .E_VERSION
  let nMax ← uint 1
  let queries ← uint 2
  let groups ← readMany (← count 2 1) (uint 1)
  require (8 ≤ nMax && nMax ≤ 28 && nMax % 2 == 0 &&
    1 ≤ queries && queries ≤ 4096 && !groups.isEmpty && groups.length ≤ 128 &&
    groups.all (fun n => 8 ≤ n && n ≤ nMax && n % 2 == 0 && tailLength queries < 2 ^ n)) .E_LENGTH
  let (phases, nPubVals, nPubSeqs) ← if version == descVersionV2 then do
    let n ← count 1 4
    require (1 ≤ n && n ≤ 64)
    let ps ← readMany n do
      let g ← uint 2
      let c ← uint 2
      require (c ≤ 4096)
      return (⟨g, c⟩ : PhaseDesc)
    let npv ← uint 2
    let nps ← uint 2
    require (npv ≤ 4096 && nps ≤ 256)
    pure (ps, npv, nps)
  else pure ([⟨groups.length, 0⟩], 0, 0)
  require ((phases.map PhaseDesc.nGroups).sum == groups.length)
  let allowV2 := version == descVersionV2
  let batches ← readMany (← count 2 18) do
    let s ← uint 1
    let m ← uint 2
    require (3 ≤ s && s ≤ 28 && 2 ≤ m && m ≤ 2 ^ (s - 2)) .E_LENGTH
    let aux ← readPlace groups queries
    require (2 * (s - 1) * s + 2 * m ≤ 2 ^ aux.bits)
    let views ← readMany (← count 4 13) (readView groups queries s allowV2)
    let blocks ← readMany (← count 4 15) do
      let o ← uint 4
      let b ← uint 1
      require (b < s)
      let sz := 2 ^ b
      let half := 2 ^ (s - 1)
      require (o % sz == 0 && (o + sz ≤ half - m || (half ≤ o && o + sz ≤ 2 ^ s - m)))
      let tid ← uint 8
      let ast := readAst b views.length false phases nPubVals nPubSeqs allowV2 65
      let cols ← readMany (← count 1 1) ast
      let tag ← uint 1
      let num ← match tag with
        | 0 => pure none
        | 1 => some <$> ast
        | _ => throw .E_NONCANONICAL
      return (⟨o, b, tid, cols, num⟩ : Block)
    require (disjointBlocks blocks)
    return (⟨s, m, aux, views, blocks⟩ : Batch)
  let sumchecks ← readMany (← count 2 17) do
    let nv ← uint 1
    let degree ← uint 1
    require (1 ≤ nv && nv ≤ 28 && 1 ≤ degree && degree ≤ 16)
    let n ← count 4 1
    let mask ← readPlace groups queries
    require (nv * (degree + 1) ≤ 2 ^ mask.bits)
    let views ← readMany (← count 4 13) (readView groups queries nv allowV2)
    let constraints ← readMany n (readAst nv views.length true phases nPubVals nPubSeqs allowV2 65)
    return (⟨nv, degree, mask, views, constraints⟩ : SumcheckDesc)
  return ⟨version, nMax, queries, groups, phases, nPubVals, nPubSeqs, batches, sumchecks⟩

def phaseGroupCount (d : CircuitDesc) : Nat :=
  (d.phases.map PhaseDesc.nGroups).sum

/-- The implicit v1 schedule and the explicit v2 schedule constraints. -/
def phaseShape (d : CircuitDesc) : Bool :=
  if d.version == descVersion then d.phases == [⟨d.groups.length, 0⟩]
  else d.version == descVersionV2 && 1 ≤ d.phases.length && d.phases.length ≤ 64 &&
    d.phases.all (fun p => p.nChallenges ≤ 4096)

def descBounds (d : CircuitDesc) : Bool :=
  8 ≤ d.nMax && d.nMax ≤ 28 && d.nMax % 2 == 0 &&
  1 ≤ d.queries && d.queries ≤ 4096 &&
  1 ≤ d.groups.length && d.groups.length ≤ 128 &&
  d.groups.all (fun n => 8 ≤ n && n ≤ d.nMax && n % 2 == 0 && tailLength d.queries < 2 ^ n)

private def finishDesc (res : CircuitDesc × Cursor) : Except RejectCode CircuitDesc :=
  if phaseGroupCount res.1 != res.1.groups.length || !phaseShape res.1 || !descBounds res.1 then .error .E_NONCANONICAL
  else if res.2.remaining == 0 then .ok res.1 else .error .E_LENGTH

def decodeCircuitDesc (raw : ByteArray) : Except RejectCode CircuitDesc :=
  (readDesc.run ⟨raw, 0⟩).bind finishDesc

theorem decodeCircuitDesc_sound_phases {raw : ByteArray} {d : CircuitDesc}
    (h : decodeCircuitDesc raw = .ok d) :
    phaseGroupCount d = d.groups.length ∧ phaseShape d = true := by
  unfold decodeCircuitDesc at h
  cases hr : readDesc.run ⟨raw, 0⟩ with
  | error e => simp [hr, Except.bind] at h
  | ok result =>
    simp only [hr, Except.bind, finishDesc] at h
    split at h
    · contradiction
    · rename_i valid
      split at h
      · cases h
        have hv : (phaseGroupCount result.1 = result.1.groups.length ∧ phaseShape result.1 = true) ∧ descBounds result.1 = true := by
          simpa [Bool.or_eq_true, not_or] using valid
        exact hv.1
      · contradiction

theorem decodeCircuitDesc_sound_bounds {raw : ByteArray} {d : CircuitDesc}
    (h : decodeCircuitDesc raw = .ok d) : descBounds d = true := by
  unfold decodeCircuitDesc at h
  cases hr : readDesc.run ⟨raw, 0⟩ with
  | error e => simp [hr, Except.bind] at h
  | ok result =>
    simp only [hr, Except.bind, finishDesc] at h
    split at h
    · contradiction
    · rename_i valid
      split at h
      · cases h
        have hv : (phaseGroupCount result.1 = result.1.groups.length ∧ phaseShape result.1 = true) ∧ descBounds result.1 = true := by
          simpa [Bool.or_eq_true, not_or] using valid
        exact hv.2
      · contradiction

/-! ## Verifier monad and loop combinators

The verifier threads a Fiat–Shamir transcript and a read cursor over the used body bytes. Every
loop is a structural recursion (`readN`, `iterM`, `collectM`, `squeezeList`, `phaseSchedule`), so
that each phase has a relational specification (`Runs`, `Iter`, `Collect`) proved equivalent to the
executable code below. -/

abbrev VerifyM := StateT Fpn2Transcript Reader

/-- `n` repetitions of a reader, in order (the effects and results of `readMany`). -/
def readN {α : Type} : Nat → Reader α → Reader (List α)
  | 0, _ => pure []
  | n + 1, r => do
    let a ← r
    let as ← readN n r
    pure (a :: as)

def read {α : Type} (r : Reader α) : VerifyM α := fun t => do
  return (← r, t)

def absorb (O : Rel3Oracles) (b : Bytes) : VerifyM Unit :=
  modify (fun t => t.absorbBytes O.hFs b)

/-- A pure transcript step. -/
def liftT {α : Type} (g : Fpn2Transcript → α × Fpn2Transcript) : VerifyM α :=
  fun t => pure (g t)

def squeeze (O : Rel3Oracles) : VerifyM Fp3 :=
  liftT (fun t => t.squeezeFp3 O.hFs)

/-- `n` successive `squeeze_fp3` calls. -/
def squeezeList (O : Rel3Oracles) : Nat → Fpn2Transcript → List Fp3 × Fpn2Transcript
  | 0, t => ([], t)
  | n + 1, t =>
    let r := t.squeezeFp3 O.hFs
    let rest := squeezeList O n r.2
    (r.1 :: rest.1, rest.2)

def squeezeN (O : Rel3Oracles) (n : Nat) : VerifyM (List Fp3) :=
  liftT (squeezeList O n)

/-- Absorb each byte string in its own frame, in order. -/
def absorbList (O : Rel3Oracles) (bs : List Bytes) (t : Fpn2Transcript) : Fpn2Transcript :=
  bs.foldl (fun t b => t.absorbBytes O.hFs b) t

def absorbAll (O : Rel3Oracles) (bs : List Bytes) : VerifyM Unit :=
  modify (absorbList O bs)

/-- Left-to-right loop with an accumulator. -/
def iterM {α β : Type} (f : α → β → VerifyM β) : List α → β → VerifyM β
  | [], b => pure b
  | a :: as, b => do
    let b' ← f a b
    iterM f as b'

/-- Left-to-right loop collecting the results. -/
def collectM {α β : Type} (f : α → VerifyM β) : List α → VerifyM (List β)
  | [] => pure []
  | a :: as => do
    let b ← f a
    let bs ← collectM f as
    pure (b :: bs)

def need (b : Bool) (e : RejectCode) : VerifyM Unit := read (require b e)

def fields (n : Nat) : VerifyM (List Fp3) := read (readN n field)

def absorbFields (O : Rel3Oracles) (n : Nat) : VerifyM (List Fp3) := do
  let vs ← fields n
  absorb O (vs.flatMap encodeFp3Bytes)
  return vs

def atF (l : List Fp3) (i : Nat) : Fp3 := l[i]?.getD Fp3.zero
def one := Fp3.one
def zero := Fp3.zero
def fp (n : Nat) : Fp3 := ⟨UInt64.ofNat (n % goldilocksP.toNat), 0, 0⟩
def sum (xs : List Fp3) := xs.foldl Fp3.add zero
def prod (xs : List Fp3) := xs.foldl Fp3.mul one
def pow (x : Fp3) (k : Nat) := (List.range k).foldl (fun a _ => a.mul x) one
def coord (r : Fp3) (b : Nat) := if b == 1 then r else one.sub r
def blockInd (o b : Nat) (r : List Fp3) := evalOnBits (o / 2 ^ b) (r.length - b) (r.drop b)
def fixedInd (fs : List (Nat × Nat)) (r : List Fp3) :=
  prod (fs.map (fun (i,b) => coord (atF r i) b))

def evalLt (r : List Fp3) (lim : Nat) : Fp3 :=
  if lim ≥ 2 ^ r.length then one else
    ((List.range r.length).reverse.foldl (fun (acc, pref) i =>
      let v := atF r i
      if lim.testBit i then (acc.add (pref.mul (one.sub v)), pref.mul v)
      else (acc, pref.mul (one.sub v))) (zero, one)).1

/-- Horner evaluation `((t_0 r + t_1) r + …) r + t_{L-1}` of a public token sequence. -/
def hornerEval (toks : List Nat) (r : Fp3) : Fp3 :=
  toks.foldl (fun acc tok => (acc.mul r).add (fp tok)) zero

def evalAst (r z vs : List Fp3) (ch : List (List Fp3)) (pubIn : PublicInputs) : Ast → Fp3
  | .const v => v
  | .view i => atF vs i
  | .eqZc is => prod (is.map (fun i => eq1 (atF z i) (atF r i)))
  | .selLt is n fs => (fixedInd fs r).mul (evalLt (is.map (atF r)) n)
  | .indexP is s fs =>
    (fixedInd fs r).mul (s.mul (sum (is.zipIdx.map (fun (i,k) => (fp (2 ^ k)).mul (atF r i)))))
  | .add a b => (evalAst r z vs ch pubIn a).add (evalAst r z vs ch pubIn b)
  | .sub a b => (evalAst r z vs ch pubIn a).sub (evalAst r z vs ch pubIn b)
  | .mul a b => (evalAst r z vs ch pubIn a).mul (evalAst r z vs ch pubIn b)
  | .scale s a => s.mul (evalAst r z vs ch pubIn a)
  | .challenge p i => atF (ch[p]?.getD []) i
  | .publicVal i => fp (pubIn.vals[i]?.getD 0)
  | .publicHorner sIdx p cIdx =>
    hornerEval (pubIn.seqs[sIdx]?.getD []) (atF (ch[p]?.getD []) cIdx)

def shiftWeight (r a : List Fp3) (d : Nat) : Fp3 := Id.run do
  let mut w := [one, zero]
  for i in List.range r.length do
    let mut ws := [zero, zero]
    for c in [0, 1] do
      for x in [0, 1] do
        let y := x + c + d / 2 ^ i % 2
        let s := y / 2
        let v := (atF w c).mul ((coord (atF r i) x).mul (coord (atF a i) (y % 2)))
        ws := ws.set s ((atF ws s).add v)
    w := ws
  return atF w 0

def weights (r : List Fp3) (degree : Nat) : List (Nat × Fp3) :=
  r.zipIdx.flatMap (fun (ri,i) => (List.range (degree+1)).map (fun k => (i*(degree+1)+k, pow ri k)))

def sparse (ws : List (Nat × Fp3)) (r : List Fp3) : Fp3 :=
  sum (ws.map (fun (i,w) => w.mul (evalOnBits i r.length r)))

/-- A linear claim `⟨F_group restricted to place, weight⟩ = value` handed to the PCS. -/
structure Claim where
  place : Place
  value : Fp3
  weight : List Fp3 → Fp3

/-- Linear weights for an unguarded view. The fixed-variable guard is applied by `viewVals`. -/
def View.weight (v : View) (r : List Fp3) : List Fp3 → Fp3 :=
  let pt := v.vars.map (fun (tag,i) => if tag == 0 then atF r i else fp i)
  if v.shift < 0 then (fun p => shiftWeight p pt v.shift.natAbs)
  else if v.shift == 0 then eqEval pt
  else (fun p => shiftWeight pt p v.shift.natAbs)

def viewClaims (views : List View) (r vs : List Fp3) : List Claim :=
  (views.zip vs).map fun (v, value) =>
    ⟨v.place, value, v.weight r⟩

/-! ## Sumcheck rounds -/

/-- One round: read `degree + 1` evaluations, check `g(0) + g(1) = target`, absorb them, squeeze
the challenge `r`; the next target is `g(r)`. Returns `(g(r), r)`. -/
def round (O : Rel3Oracles) (degree : Nat) (target : Fp3) (err : RejectCode) :
    VerifyM (Fp3 × Fp3) := do
  let vs ← fields (degree+1)
  need ((atF vs 0).add (atF vs 1) == target) err
  absorb O (vs.flatMap encodeFp3Bytes)
  let r ← squeeze O
  return (lagrangeEval vs r, r)

/-- `n` rounds from `start`; returns the last target and the challenges in order. -/
def rounds (O : Rel3Oracles) (n degree : Nat) (start : Fp3) (err : RejectCode) :
    VerifyM (Fp3 × List Fp3) :=
  iterM (fun (_ : Nat) (acc : Fp3 × List Fp3) => do
    let vr ← round O degree acc.1 err
    pure (vr.1, acc.2 ++ [vr.2])) (List.range n) (start, [])

/-! ## Libra-masked symbolic sumcheck -/

/-- View values at the sumcheck point with their fixed-variable indicators. -/
def viewVals (views : List View) (vs r : List Fp3) : List Fp3 :=
  (views.zip vs).map (fun (v,x) => x.mul (fixedInd v.fixed r))

/-- `Σ_j λ_j · C_j(r)`: the batched symbolic constraint value at the sumcheck point. -/
def scLhs (sc : SumcheckDesc) (ch : List (List Fp3)) (pubIn : PublicInputs)
    (z ls r vs : List Fp3) : Fp3 :=
  sum ((sc.constraints.zip ls).map
    (fun (a,l) => l.mul (evalAst r z (viewVals sc.views vs r) ch pubIn a)))

def scClaims (sc : SumcheckDesc) (r vs : List Fp3) : List Claim :=
  viewClaims sc.views r vs ++ [⟨sc.mask, atF vs sc.views.length, sparse (weights r sc.degree)⟩]

def checkSumcheck (O : Rel3Oracles) (sc : SumcheckDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) : VerifyM (List Claim) := do
  let z ← squeezeN O sc.vars
  let ls ← squeezeN O sc.constraints.length
  let g ← read field
  absorb O (natLE 4 sc.vars ++ encodeFp3Bytes g)
  let rho ← squeeze O
  let tr ← rounds O sc.vars sc.degree (rho.mul g) .E_SUMCHECK
  let vs ← absorbFields O (sc.views.length + 1)
  need ((scLhs sc ch pubIn z ls tr.2 vs).add (rho.mul (atF vs sc.views.length)) == tr.1) .E_SUMCHECK
  return scClaims sc tr.2 vs

/-! ## Masked fractional GKR lookup batches -/

def frac (vs : List Fp3) : Fp3 × Fp3 :=
  let nl := atF vs 0
  let dl := atF vs 1
  let nr := atF vs 2
  let dr := atF vs 3
  ((nl.mul dr).add (nr.mul dl), dl.mul dr)

/-- Loop state of the GKR layers: the last children, the branch challenge, the point and the
Libra claims collected so far (most recent first). -/
structure GkrLoop where
  children : List Fp3
  br : Fp3
  r : List Fp3
  cs : List Claim

/-- Masked layer `k ≥ 1`: `k` degree-3 rounds from `n + α d + λ G_sum`, then the layer equation
`eq(r, pt) (n' + α d') + λ g_r = target`. -/
def gkrLayer (O : Rel3Oracles) (b : Batch) (k : Nat) (st : GkrLoop) : VerifyM GkrLoop := do
  let n := mix (atF st.children 0) (atF st.children 2) st.br
  let d := mix (atF st.children 1) (atF st.children 3) st.br
  let alpha ← squeeze O
  let gs ← absorbFields O 1
  let lam ← squeeze O
  let tp ← rounds O k 3 ((n.add (alpha.mul d)).add (lam.mul (atF gs 0))) .E_GKR
  let children ← absorbFields O 5
  need (((eqEval st.r tp.2).mul ((frac children).1.add (alpha.mul (frac children).2))).add
    (lam.mul (atF children 4)) == tp.1) .E_GKR
  let br ← squeeze O
  pure ⟨children, br, br :: tp.2,
    ⟨b.aux, atF children 4, sparse ((weights tp.2 3).map (fun (i,w) => (2*(k-1)*k+i,w)))⟩ :: st.cs⟩

/-- Leaf accumulators of a batch: numerator, denominator, covered indicator mass and the sparse
weights of the two auxiliary mask claims. -/
structure LeafAcc where
  num : Fp3
  den : Fp3
  covered : Fp3
  aw : List (Nat × Fp3)
  dw : List (Nat × Fp3)

/-- The leaf multilinear equations of a batch at the point `r`: every block contributes its
numerator and `γ − fingerprint` under its block indicator; the `m_mask` reserved pairs contribute
the committed blinders (the last pair commits separate left/right denominators and no
numerator). -/
def batchLeaf (b : Batch) (gamma beta : Fp3) (ch : List (List Fp3)) (pubIn : PublicInputs)
    (r vs : List Fp3) : LeafAcc := Id.run do
  let vals := viewVals b.views vs r
  let va := atF vs b.views.length
  let vd := atF vs (b.views.length+1)
  let mut num := va
  let mut den := vd
  let mut covered := zero
  for blk in b.blocks do
    let ind := blockInd blk.offset blk.bits r
    let ev := fun a => evalAst (r.take blk.bits) [] vals ch pubIn a
    let fingerprint := (fp blk.tid).add
      (sum (blk.cols.zipIdx.map (fun (a,i) => (pow beta (i+1)).mul (ev a))))
    num := num.add (ind.mul ((blk.num.map ev).getD one))
    den := den.add (ind.mul (gamma.sub fingerprint))
    covered := covered.add ind
  let base := 2 * (b.height-1) * b.height
  let mut aw := []
  let mut dw := []
  for i in List.range b.masks do
    let l := evalOnBits (2 ^ (b.height-1) - b.masks + i) b.height r
    let rr := evalOnBits (2 ^ b.height - b.masks + i) b.height r
    covered := covered.add (l.add rr)
    if i+1 == b.masks then
      dw := (base+b.masks+i,l) :: (base+i,rr) :: dw
    else
      aw := (base+i,l.sub rr) :: aw
      dw := (base+b.masks+i,l.add rr) :: dw
  return ⟨num, den, covered, aw, dw⟩

def batchClaims (b : Batch) (st : GkrLoop) (vs : List Fp3) (leaf : LeafAcc) : List Claim :=
  viewClaims b.views st.r vs ++
    [⟨b.aux, atF vs b.views.length, sparse leaf.aw⟩,
     ⟨b.aux, atF vs (b.views.length+1), sparse leaf.dw⟩] ++ st.cs.reverse

def checkBatch (O : Rel3Oracles) (b : Batch) (gamma beta : Fp3)
    (ch : List (List Fp3)) (pubIn : PublicInputs) : VerifyM (List Claim) := do
  let root ← absorbFields O 2
  need (atF root 0 == zero && atF root 1 != zero) .E_GKR_ROOT
  let children ← absorbFields O 4
  need (frac children == (atF root 0, atF root 1)) .E_GKR
  let br ← squeeze O
  let st ← iterM (gkrLayer O b) ((List.range (b.height - 1)).map (· + 1)) ⟨children, br, [br], []⟩
  let vs ← absorbFields O (b.views.length + 2)
  need ((batchLeaf b gamma beta ch pubIn st.r vs).num
      == mix (atF st.children 0) (atF st.children 2) st.br &&
    (batchLeaf b gamma beta ch pubIn st.r vs).den.add
        (one.sub (batchLeaf b gamma beta ch pubIn st.r vs).covered)
      == mix (atF st.children 1) (atF st.children 3) st.br) .E_GKR
  return batchClaims b st vs (batchLeaf b gamma beta ch pubIn st.r vs)

/-! ## Multi-size layer-injection PCS -/

def injectLayer (n ng : Nat) : Nat := (n-ng)/2
def depth (n t : Nat) : Nat := n+1-2*t
def cosetBytes (depth : Nat) : Nat := 96 + depth*32
def chainBytes (n : Nat) : Nat :=
  n*72 + (n/2-1)*32 + 24
def queryBytes (n : Nat) : Nat :=
  ((List.range (n/2)).map (fun t => cosetBytes (depth n t))).sum

def libraBits (d : CircuitDesc) : Nat :=
  ((List.range 11).map (fun i => 8+2*i)).find?
    (fun n => 3*d.nMax + tailLength d.queries ≤ 2 ^ n) |>.getD 28

def bodyUsed (d : CircuitDesc) : Nat :=
  let n := d.nMax
  let g := d.groups.length
  let nl := libraBits d
  let gb := d.batches.map fun b =>
    144 + ((List.range (b.height - 1)).map (fun i => 144 + 96*(i+1))).sum +
      24*(b.views.length+2)
  let sc := d.sumchecks.map fun s => 24*(2 + s.vars*(s.degree+1) + s.views.length)
  let main := queryBytes n + (d.groups.map (fun ng => cosetBytes (ng+1))).sum
  64 + 32*g + gb.sum + sc.sum + 64 + 24 + 72*n + 24*(g+2) +
    chainBytes nl + chainBytes n + d.queries*(queryBytes nl + main)

/-- Read one coset opening (four values and a `dep`-node Merkle path) and authenticate it against
`root` at coset index `pos`. -/
def readCoset (O : Rel3Oracles) (root : Bytes) (dep pos : Nat) : VerifyM F3x4 := do
  let raw ← read (take 96)
  let vr ← read (liftExcept (Codec.fp3x4.dec raw))
  let path ← read (readN dep (take 32))
  need (cosetRoot O (merkleLeaf O raw) pos path == root) .E_MERKLE
  return vr.1

/-- A group injected into the main fold chain at `layer`: its root, the batching coefficient
`θ^(g+1)` and its claimed evaluation. -/
structure Injection where
  layer : Nat
  root : Bytes
  coeff : Fp3
  value : Fp3

/-- Loop state of the chain sumcheck: target, fold roots, challenges and `eq(ip[:i], rs[:i])`. -/
structure ChainAcc where
  target : Fp3
  roots : List Bytes
  rs : List Fp3
  lo : Fp3

/-- At the start of fold layer `i / 2` (even `i`), every group injected at that layer adds
`θ^(g+1) · lo · v_g` to the running target. -/
def injectTarget (injects : List Injection) (i : Nat) (lo target : Fp3) : Fp3 :=
  if i % 2 == 0 then
    injects.foldl (fun t g => if g.layer == i/2 then t.add (g.coeff.mul (lo.mul g.value)) else t)
      target
  else target

/-- Round `i` of the chain: a degree-2 round from the injected target; after an odd round that is
not the last one, the next fold root is read and absorbed. -/
def chainRound (O : Rel3Oracles) (n : Nat) (injects : List Injection) (ip : List Fp3)
    (i : Nat) (a : ChainAcc) : VerifyM ChainAcc := do
  let vr ← round O 2 (injectTarget injects i a.lo a.target) .E_SUMCHECK
  if i % 2 == 1 && i+1 < n then do
    let rt ← read (take 32)
    absorb O rt
    pure ⟨vr.1, a.roots ++ [rt], a.rs ++ [vr.2], a.lo.mul (eq1 (atF ip i) vr.2)⟩
  else
    pure ⟨vr.1, a.roots, a.rs ++ [vr.2], a.lo.mul (eq1 (atF ip i) vr.2)⟩

/-- `q` query positions: `int_le(squeeze_bytes(8)) mod 2^(n+1)` each. -/
def squeezePositions (O : Rel3Oracles) (n : Nat) : Nat → Fpn2Transcript → List Nat × Fpn2Transcript
  | 0, t => ([], t)
  | q + 1, t =>
    let b := t.squeezeBytes O.hFs 8
    let rest := squeezePositions O n q b.2
    (leNat b.1 % 2 ^ (n+1) :: rest.1, rest.2)

/-- Add the coset of an injected group (opened at the same position) to the running coset. -/
def injectCoset (O : Rel3Oracles) (dep pos t : Nat) (g : Injection) (acc : F3x4) :
    VerifyM F3x4 :=
  if g.layer == t then do
    let v ← readCoset O g.root dep pos
    pure (acc.1.add (g.coeff.mul v.1), acc.2.1.add (g.coeff.mul v.2.1),
      acc.2.2.1.add (g.coeff.mul v.2.2.1), acc.2.2.2.add (g.coeff.mul v.2.2.2))
  else pure acc

/-- Fold layer `t` of one query, state `(pos, prev)`: open the chain coset at `roots[t]`, check
the slot against the previous fold (`t > 0`), add the injected group cosets and fold. -/
def foldStep (O : Rel3Oracles) (n q : Nat) (roots : List Bytes) (injects : List Injection)
    (rs : List Fp3) (t : Nat) (st : Nat × Fp3) : VerifyM (Nat × Fp3) := do
  let base ← readCoset O (roots[t]?.getD []) (depth n t) (st.1 % 2 ^ depth n t)
  need (t == 0 || sel4 base (st.1 / 2 ^ depth n t) == st.2) .E_FOLD
  let comb ← iterM (injectCoset O (depth n t) (st.1 % 2 ^ depth n t) t) injects base
  pure (st.1 % 2 ^ depth n t,
    fold4 comb (foldXInv ⟨n,q⟩ t (st.1 % 2 ^ depth n t)) (rel3IotaInv.getD 0)
      (atF rs (2*t)) (atF rs (2*t+1)))

/-- One query: all `n / 2` fold layers from position `p`, the last fold equals `FINAL`. -/
def queryCheck (O : Rel3Oracles) (n q : Nat) (roots : List Bytes) (injects : List Injection)
    (rs : List Fp3) (v : Fp3) (p : Nat) (_ : Unit) : VerifyM Unit := do
  let st ← iterM (foldStep O n q roots injects rs) (List.range (n/2)) (p, zero)
  need (st.2 == v) .E_FOLD

/-- Shared chain for the standalone Libra opening and the main PCS with layer injections. -/
def openChain (O : Rel3Oracles) (n q : Nat) (root : Bytes) (start : Fp3)
    (injects : List Injection) (ip : List Fp3) (weight : List Fp3 → Fp3) :
    VerifyM Unit := do
  let a ← iterM (chainRound O n injects ip) (List.range n) ⟨start, [root], [], one⟩
  let final ← absorbFields O 1
  need ((atF final 0).mul (weight a.rs) == a.target) .E_FINAL
  let positions ← liftT (squeezePositions O n q)
  iterM (queryCheck O n q a.roots injects a.rs (atF final 0)) positions ()

/-- Per-group claim batching: absorb the claim count, squeeze one `μ` per claim. -/
def groupBatch (O : Rel3Oracles) (claims : List Claim) (i : Nat) :
    VerifyM (List (Claim × Fp3)) := do
  absorb O (natLE 4 (claims.filter (fun c => c.place.group == i)).length)
  let mus ← squeezeN O (claims.filter (fun c => c.place.group == i)).length
  return (claims.filter (fun c => c.place.group == i)).zip mus

/-- The Step-A final value: `λ e_L + Σ_g μ^g · lo_g · v_g · W_g(pt_g)`. -/
def pcsExpect (d : CircuitDesc) (gs : List (List (Claim × Fp3))) (mu lam : Fp3)
    (ip vs : List Fp3) : Fp3 := Id.run do
  let el := atF vs (d.groups.length+1)
  let mut expect := lam.mul el
  for (ng,i) in d.groups.zipIdx do
    let s := d.nMax - ng
    let lo := prod ((ip.take s).map (fun r => one.sub r))
    let pt := ip.drop s
    let w := sum ((gs[i]?.getD []).map fun (c,m) =>
      (m.mul (blockInd c.place.offset c.place.bits pt)).mul (c.weight (pt.take c.place.bits)))
    expect := expect.add (((pow mu i).mul lo).mul ((atF vs i).mul w))
  return expect

def pcsInjects (d : CircuitDesc) (roots : List Bytes) (theta : Fp3) (vs : List Fp3) :
    List Injection :=
  d.groups.zipIdx.map (fun (ng,i) =>
    ⟨injectLayer d.nMax ng, roots[i]?.getD [], pow theta (i+1), atF vs i⟩)

def pcsStart (gs : List (List (Claim × Fp3))) (mu lam gSum : Fp3) : Fp3 :=
  (lam.mul gSum).add
    (sum ((gs.map (fun cs => sum (cs.map (fun (c,m) => m.mul c.value)))).zipIdx.map
      (fun (y,i) => (pow mu i).mul y)))

def checkPcs (O : Rel3Oracles) (d : CircuitDesc) (roots : List Bytes)
    (claims : List Claim) : VerifyM Unit := do
  let gs ← collectM (groupBatch O claims) (List.range d.groups.length)
  let rootB ← read (take 32)
  let rootL ← read (take 32)
  let gSum ← read field
  absorbAll O roots
  absorb O rootB
  absorb O rootL
  absorb O ((gs.map (fun cs => sum (cs.map (fun (c,m) => m.mul c.value)))).flatMap encodeFp3Bytes)
  absorb O (encodeFp3Bytes gSum)
  let mu ← squeeze O
  let lam ← squeeze O
  let ti ← rounds O d.nMax 2 (pcsStart gs mu lam gSum) .E_SUMCHECK
  let vs ← absorbFields O (d.groups.length+2)
  need (pcsExpect d gs mu lam ti.2 vs == ti.1) .E_SUMCHECK
  openChain O (libraBits d) d.queries rootL (atF vs (d.groups.length+1)) [] []
    (sparse (weights ti.2 2))
  let theta ← squeeze O
  openChain O d.nMax d.queries rootB (atF vs d.groups.length) (pcsInjects d roots theta vs) ti.2
    (eqEval ti.2)

/-! ## Multi-phase Fiat–Shamir schedule and the body -/

/-- **The multi-phase challenge schedule.** For each phase in descriptor order: absorb its next
`nGroups` group roots (one frame per root), then squeeze `nChallenges` field elements. Returns the
per-phase challenge lists and the transcript after the last phase. -/
def phaseSchedule (O : Rel3Oracles) :
    List PhaseDesc → List Bytes → Fpn2Transcript → List (List Fp3) × Fpn2Transcript
  | [], _, t => ([], t)
  | ph :: phs, rest, t =>
    let cs := squeezeList O ph.nChallenges (absorbList O (rest.take ph.nGroups) t)
    let more := phaseSchedule O phs (rest.drop ph.nGroups) cs.2
    (cs.1 :: more.1, more.2)

/-- All GKR batches under one pair `(γ, β)` (squeezed only when there is a batch). -/
def checkBatches (O : Rel3Oracles) (d : CircuitDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) : VerifyM (List Claim) :=
  if d.batches.isEmpty then pure [] else do
    let gamma ← squeeze O
    let beta ← squeeze O
    iterM (fun b (claims : List Claim) => do
      let cs ← checkBatch O b gamma beta ch pubIn
      pure (claims ++ cs)) d.batches []

def checkSumchecks (O : Rel3Oracles) (d : CircuitDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (claims : List Claim) : VerifyM (List Claim) :=
  iterM (fun sc (claims : List Claim) => do
    let cs ← checkSumcheck O sc ch pubIn
    pure (claims ++ cs)) d.sumchecks claims

/-- Transcript prelude: header, circuit digest, statement digest and (when the descriptor has
public inputs) the canonical `FPN2PUB\0` bytes, each in its own frame. -/
def preludeAbsorb (O : Rel3Oracles) (d : CircuitDesc) (header circuit stmt rawPub : Bytes)
    (t : Fpn2Transcript) : Fpn2Transcript :=
  let t3 := ((t.absorbBytes O.hFs header).absorbBytes O.hFs circuit).absorbBytes O.hFs stmt
  if d.nPublicVals > 0 || d.nPublicSeqs > 0 then t3.absorbBytes O.hFs rawPub else t3

def verifyBody (O : Rel3Oracles) (d : CircuitDesc) (header : Bytes)
    (rawPub : Bytes) (pubIn : PublicInputs) : VerifyM Unit := do
  let circuit ← read (take 32)
  let stmt ← read (take 32)
  let roots ← read (readN d.groups.length (take 32))
  modify (preludeAbsorb O d header circuit stmt rawPub)
  let challenges ← liftT (phaseSchedule O d.phases roots)
  let claimsG ← checkBatches O d challenges pubIn
  let claims ← checkSumchecks O d challenges pubIn claimsG
  checkPcs O d roots claims

/-! ## Relational semantics of the verifier monad

`Runs m s a s'`: from the state `s` (transcript and cursor) the computation `m` succeeds with
result `a` and final state `s'`. The lemmas below turn every `do` block of the verifier into the
existential statement of its intermediate values; the reject code of a failed check does not
appear, since only acceptance is specified. -/

structure VState where
  tr : Fpn2Transcript
  cur : Cursor

def Runs {α : Type} (m : VerifyM α) (s : VState) (a : α) (s' : VState) : Prop :=
  m s.tr s.cur = .ok ((a, s'.tr), s'.cur)

theorem runs_bind {α β : Type} (x : VerifyM α) (f : α → VerifyM β) (s : VState) (b : β)
    (s'' : VState) :
    Runs (x >>= f) s b s'' ↔ ∃ a s', Runs x s a s' ∧ Runs (f a) s' b s'' := by
  unfold Runs
  rw [show (x >>= f) s.tr s.cur = (x s.tr s.cur).bind (fun r => f r.1.1 r.1.2 r.2) from rfl]
  cases hx : x s.tr s.cur with
  | error e =>
    constructor
    · intro h; cases h
    · rintro ⟨_, _, h, _⟩; cases h
  | ok r =>
    obtain ⟨⟨a, t'⟩, c'⟩ := r
    constructor
    · intro h; exact ⟨a, ⟨t', c'⟩, rfl, h⟩
    · rintro ⟨a', ⟨t1, c1⟩, h1, h2⟩
      cases h1
      exact h2

theorem runs_pure {α : Type} (a b : α) (s s' : VState) :
    Runs (pure a : VerifyM α) s b s' ↔ b = a ∧ s' = s := by
  obtain ⟨t, c⟩ := s
  obtain ⟨t', c'⟩ := s'
  constructor
  · intro h; cases h; exact ⟨rfl, rfl⟩
  · rintro ⟨rfl, h⟩; cases h; rfl

theorem runs_read {α : Type} (r : Reader α) (s : VState) (a : α) (s' : VState) :
    Runs (read r) s a s' ↔ ∃ c, r s.cur = .ok (a, c) ∧ s' = ⟨s.tr, c⟩ := by
  obtain ⟨t, c⟩ := s
  obtain ⟨t', c'⟩ := s'
  unfold Runs
  rw [show read r t c = (r c).bind (fun p => .ok ((p.1, t), p.2)) from rfl]
  cases hr : r c with
  | error e =>
    constructor
    · intro h; cases h
    · rintro ⟨_, h, _⟩; cases h
  | ok p =>
    obtain ⟨a', c1⟩ := p
    constructor
    · intro h; cases h; exact ⟨_, rfl, rfl⟩
    · rintro ⟨c2, h1, h2⟩; cases h1; cases h2; rfl

theorem runs_modify (g : Fpn2Transcript → Fpn2Transcript) (s : VState) (u : PUnit) (s' : VState) :
    Runs (modify g : VerifyM PUnit) s u s' ↔ s' = ⟨g s.tr, s.cur⟩ := by
  obtain ⟨t, c⟩ := s
  obtain ⟨t', c'⟩ := s'
  constructor
  · intro h; cases h; rfl
  · intro h; cases h; rfl

theorem runs_liftT {α : Type} (g : Fpn2Transcript → α × Fpn2Transcript) (s : VState) (a : α)
    (s' : VState) : Runs (liftT g) s a s' ↔ a = (g s.tr).1 ∧ s' = ⟨(g s.tr).2, s.cur⟩ := by
  obtain ⟨t, c⟩ := s
  obtain ⟨t', c'⟩ := s'
  unfold Runs
  rw [show liftT g t c = .ok (((g t).1, (g t).2), c) from rfl]
  simp only [Except.ok.injEq, Prod.mk.injEq, VState.mk.injEq]
  constructor
  · rintro ⟨⟨h1, h2⟩, h3⟩; exact ⟨h1.symm, h2.symm, h3.symm⟩
  · rintro ⟨h1, h2, h3⟩; exact ⟨⟨h1.symm, h2.symm⟩, h3.symm⟩

theorem runs_need (b : Bool) (e : RejectCode) (s : VState) (u : PUnit) (s' : VState) :
    Runs (need b e) s u s' ↔ b = true ∧ s' = s := by
  obtain ⟨t, c⟩ := s
  obtain ⟨t', c'⟩ := s'
  cases b
  · constructor
    · intro h; cases h
    · rintro ⟨h, _⟩; cases h
  · constructor
    · intro h; cases h; exact ⟨rfl, rfl⟩
    · rintro ⟨_, h⟩; cases h; rfl

theorem runs_ite {α : Type} (c : Prop) [Decidable c] (x y : VerifyM α) (s : VState) (a : α)
    (s' : VState) :
    Runs (if c then x else y) s a s' ↔ (c ∧ Runs x s a s') ∨ (¬ c ∧ Runs y s a s') := by
  by_cases h : c <;> simp [h]

/-! ### Bind forms of the primitive steps -/

theorem runs_bind_read {α β : Type} (r : Reader α) (f : α → VerifyM β) (s : VState) (b : β)
    (s' : VState) :
    Runs (read r >>= f) s b s' ↔ ∃ a c, r s.cur = .ok (a, c) ∧ Runs (f a) ⟨s.tr, c⟩ b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨a, s1, h1, h2⟩
    obtain ⟨c, hc, rfl⟩ := (runs_read _ _ _ _).mp h1
    exact ⟨a, c, hc, h2⟩
  · rintro ⟨a, c, hc, h2⟩
    exact ⟨a, _, (runs_read _ _ _ _).mpr ⟨c, hc, rfl⟩, h2⟩

theorem runs_bind_modify {β : Type} (g : Fpn2Transcript → Fpn2Transcript)
    (f : PUnit → VerifyM β) (s : VState) (b : β) (s' : VState) :
    Runs ((modify g : VerifyM PUnit) >>= f) s b s' ↔ Runs (f ⟨⟩) ⟨g s.tr, s.cur⟩ b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨u, s1, h1, h2⟩
    obtain rfl := (runs_modify _ _ _ _).mp h1
    exact h2
  · intro h2
    exact ⟨⟨⟩, _, (runs_modify _ _ _ _).mpr rfl, h2⟩

theorem runs_bind_absorb {β : Type} (O : Rel3Oracles) (x : Bytes) (f : PUnit → VerifyM β)
    (s : VState) (b : β) (s' : VState) :
    Runs (absorb O x >>= f) s b s' ↔ Runs (f ⟨⟩) ⟨s.tr.absorbBytes O.hFs x, s.cur⟩ b s' :=
  runs_bind_modify _ f s b s'

theorem runs_bind_absorbAll {β : Type} (O : Rel3Oracles) (xs : List Bytes) (f : PUnit → VerifyM β)
    (s : VState) (b : β) (s' : VState) :
    Runs (absorbAll O xs >>= f) s b s' ↔ Runs (f ⟨⟩) ⟨absorbList O xs s.tr, s.cur⟩ b s' :=
  runs_bind_modify _ f s b s'

theorem runs_bind_liftT {α β : Type} (g : Fpn2Transcript → α × Fpn2Transcript)
    (f : α → VerifyM β) (s : VState) (b : β) (s' : VState) :
    Runs (liftT g >>= f) s b s' ↔ Runs (f (g s.tr).1) ⟨(g s.tr).2, s.cur⟩ b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨a, s1, h1, h2⟩
    obtain ⟨rfl, rfl⟩ := (runs_liftT _ _ _ _).mp h1
    exact h2
  · intro h2
    exact ⟨_, _, (runs_liftT _ _ _ _).mpr ⟨rfl, rfl⟩, h2⟩

theorem runs_bind_squeeze {β : Type} (O : Rel3Oracles) (f : Fp3 → VerifyM β) (s : VState) (b : β)
    (s' : VState) :
    Runs (squeeze O >>= f) s b s'
      ↔ Runs (f (s.tr.squeezeFp3 O.hFs).1) ⟨(s.tr.squeezeFp3 O.hFs).2, s.cur⟩ b s' :=
  runs_bind_liftT _ f s b s'

theorem runs_bind_squeezeN {β : Type} (O : Rel3Oracles) (n : Nat) (f : List Fp3 → VerifyM β)
    (s : VState) (b : β) (s' : VState) :
    Runs (squeezeN O n >>= f) s b s'
      ↔ Runs (f (squeezeList O n s.tr).1) ⟨(squeezeList O n s.tr).2, s.cur⟩ b s' :=
  runs_bind_liftT _ f s b s'

theorem runs_bind_need {β : Type} (c : Bool) (e : RejectCode) (f : PUnit → VerifyM β)
    (s : VState) (b : β) (s' : VState) :
    Runs (need c e >>= f) s b s' ↔ c = true ∧ Runs (f ⟨⟩) s b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨u, s1, h1, h2⟩
    obtain ⟨hc, rfl⟩ := (runs_need _ _ _ _ _).mp h1
    exact ⟨hc, h2⟩
  · rintro ⟨hc, h2⟩
    exact ⟨⟨⟩, _, (runs_need _ _ _ _ _).mpr ⟨hc, rfl⟩, h2⟩

theorem runs_bind_fields {β : Type} (n : Nat) (f : List Fp3 → VerifyM β) (s : VState) (b : β)
    (s' : VState) :
    Runs (fields n >>= f) s b s'
      ↔ ∃ vs c, readN n field s.cur = .ok (vs, c) ∧ Runs (f vs) ⟨s.tr, c⟩ b s' :=
  runs_bind_read _ f s b s'

theorem runs_bind_absorbFields {β : Type} (O : Rel3Oracles) (n : Nat) (f : List Fp3 → VerifyM β)
    (s : VState) (b : β) (s' : VState) :
    Runs (absorbFields O n >>= f) s b s'
      ↔ ∃ vs c, readN n field s.cur = .ok (vs, c) ∧
          Runs (f vs) ⟨s.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes), c⟩ b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨vs, s1, h1, h2⟩
    unfold absorbFields at h1
    rw [runs_bind_fields] at h1
    obtain ⟨vs', c, hr, h1⟩ := h1
    rw [runs_bind_absorb, runs_pure] at h1
    obtain ⟨rfl, rfl⟩ := h1
    exact ⟨vs, c, hr, h2⟩
  · rintro ⟨vs, c, hr, h2⟩
    refine ⟨vs, _, ?_, h2⟩
    unfold absorbFields
    rw [runs_bind_fields]
    refine ⟨vs, c, hr, ?_⟩
    rw [runs_bind_absorb, runs_pure]
    exact ⟨rfl, rfl⟩

/-! ### Loops -/

/-- The relational counterpart of `iterM`: every step satisfies `R` and accumulator and state
chain through the list. -/
inductive Iter {α β : Type} (R : α → β → VState → β → VState → Prop) :
    List α → β → VState → β → VState → Prop where
  | nil (b : β) (s : VState) : Iter R [] b s b s
  | cons (a : α) (as : List α) (b : β) (s : VState) (b' : β) (s' : VState) (b'' : β)
      (s'' : VState) :
      R a b s b' s' → Iter R as b' s' b'' s'' → Iter R (a :: as) b s b'' s''

theorem runs_iterM {α β : Type} (f : α → β → VerifyM β) (R : α → β → VState → β → VState → Prop)
    (h : ∀ a b s b' s', Runs (f a b) s b' s' ↔ R a b s b' s') (l : List α) (b : β) (s : VState)
    (b' : β) (s' : VState) : Runs (iterM f l b) s b' s' ↔ Iter R l b s b' s' := by
  induction l generalizing b s with
  | nil =>
    rw [show iterM f [] b = pure b from rfl, runs_pure]
    constructor
    · rintro ⟨rfl, rfl⟩; exact .nil _ _
    · intro h'; cases h'; exact ⟨rfl, rfl⟩
  | cons a as ih =>
    rw [show iterM f (a :: as) b = (f a b >>= fun b' => iterM f as b') from rfl, runs_bind]
    constructor
    · rintro ⟨b1, s1, h1, h2⟩
      exact .cons _ _ _ _ _ _ _ _ ((h _ _ _ _ _).mp h1) ((ih _ _).mp h2)
    · intro h'
      cases h' with
      | cons _ _ _ _ b1 s1 _ _ h1 h2 => exact ⟨b1, s1, (h _ _ _ _ _).mpr h1, (ih _ _).mpr h2⟩

theorem Iter.imp {α β : Type} {R R' : α → β → VState → β → VState → Prop}
    (himp : ∀ a b s b' s', R a b s b' s' → R' a b s b' s') {l : List α} {b : β} {s : VState}
    {b' : β} {s' : VState} (h : Iter R l b s b' s') : Iter R' l b s b' s' := by
  induction h with
  | nil b s => exact .nil b s
  | cons a as b s b' s' b'' s'' h1 _ ih => exact .cons _ _ _ _ _ _ _ _ (himp _ _ _ _ _ h1) ih

/-- The relational counterpart of `collectM`. -/
inductive Collect {α β : Type} (R : α → VState → β → VState → Prop) :
    List α → VState → List β → VState → Prop where
  | nil (s : VState) : Collect R [] s [] s
  | cons (a : α) (as : List α) (s : VState) (b : β) (s' : VState) (bs : List β) (s'' : VState) :
      R a s b s' → Collect R as s' bs s'' → Collect R (a :: as) s (b :: bs) s''

theorem runs_collectM {α β : Type} (f : α → VerifyM β) (R : α → VState → β → VState → Prop)
    (h : ∀ a s b s', Runs (f a) s b s' ↔ R a s b s') (l : List α) (s : VState) (bs : List β)
    (s' : VState) : Runs (collectM f l) s bs s' ↔ Collect R l s bs s' := by
  induction l generalizing s bs with
  | nil =>
    rw [show collectM f [] = pure [] from rfl, runs_pure]
    constructor
    · rintro ⟨rfl, rfl⟩; exact .nil _
    · intro h'; cases h'; exact ⟨rfl, rfl⟩
  | cons a as ih =>
    rw [show collectM f (a :: as)
      = (f a >>= fun b => collectM f as >>= fun bs => pure (b :: bs)) from rfl, runs_bind]
    constructor
    · rintro ⟨b1, s1, h1, h2⟩
      rw [runs_bind] at h2
      obtain ⟨bs1, s2, h2, h3⟩ := h2
      obtain ⟨rfl, rfl⟩ := (runs_pure _ _ _ _).mp h3
      exact .cons _ _ _ _ _ _ _ ((h _ _ _ _).mp h1) ((ih _ _).mp h2)
    · intro h'
      cases h' with
      | cons _ _ _ b1 s1 bs1 _ h1 h2 =>
        refine ⟨b1, s1, (h _ _ _ _).mpr h1, ?_⟩
        rw [runs_bind]
        exact ⟨bs1, _, (ih _ _).mpr h2, (runs_pure _ _ _ _).mpr ⟨rfl, rfl⟩⟩

/-! ## Typed specification of the phases -/

/-- **One sumcheck round.** The `degree + 1` evaluations `vs` of the round polynomial are read at
the cursor, `g(0) + g(1)` equals the running target, the challenge `r` is squeezed after absorbing
exactly the wire bytes of `vs`, and the round returns `(g(r), r)`. -/
def RoundSpec (O : Rel3Oracles) (degree : Nat) (target : Fp3) (s : VState) (out : Fp3 × Fp3)
    (s' : VState) : Prop :=
  ∃ vs c, readN (degree + 1) field s.cur = .ok (vs, c) ∧
    (atF vs 0).add (atF vs 1) = target ∧
    out = (lagrangeEval vs
        ((s.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs).1,
      ((s.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs).1) ∧
    s' = ⟨((s.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs).2, c⟩

theorem runs_round (O : Rel3Oracles) (degree : Nat) (target : Fp3) (err : RejectCode)
    (s : VState) (out : Fp3 × Fp3) (s' : VState) :
    Runs (round O degree target err) s out s' ↔ RoundSpec O degree target s out s' := by
  unfold round RoundSpec
  simp only [runs_bind_fields, runs_bind_need, runs_bind_absorb, runs_bind_squeeze, runs_pure,
    beq_iff_eq]

/-- One step of a run of rounds: a round from the current target; the challenge is appended. -/
def RoundsStep (O : Rel3Oracles) (degree : Nat) (_ : Nat) (acc : Fp3 × List Fp3) (s : VState)
    (acc' : Fp3 × List Fp3) (s' : VState) : Prop :=
  ∃ vr, RoundSpec O degree acc.1 s vr s' ∧ acc' = (vr.1, acc.2 ++ [vr.2])

/-- **`n` chained rounds** from `start`: the result is the last target and the challenges. -/
def RoundsSpec (O : Rel3Oracles) (n degree : Nat) (start : Fp3) (s : VState)
    (out : Fp3 × List Fp3) (s' : VState) : Prop :=
  Iter (RoundsStep O degree) (List.range n) (start, []) s out s'

theorem runs_rounds (O : Rel3Oracles) (n degree : Nat) (start : Fp3) (err : RejectCode)
    (s : VState) (out : Fp3 × List Fp3) (s' : VState) :
    Runs (rounds O n degree start err) s out s' ↔ RoundsSpec O n degree start s out s' := by
  unfold rounds RoundsSpec
  refine runs_iterM _ _ (fun a b s b' s' => ?_) _ _ _ _ _
  unfold RoundsStep
  rw [runs_bind]
  constructor
  · rintro ⟨vr, s1, h1, h2⟩
    obtain ⟨rfl, rfl⟩ := (runs_pure _ _ _ _).mp h2
    exact ⟨vr, (runs_round _ _ _ _ _ _ _).mp h1, rfl⟩
  · rintro ⟨vr, h1, rfl⟩
    exact ⟨vr, _, (runs_round _ _ _ _ _ _ _).mpr h1, (runs_pure _ _ _ _).mpr ⟨rfl, rfl⟩⟩

theorem runs_bind_of {α β : Type} {x : VerifyM α} {P : VState → α → VState → Prop}
    (hx : ∀ s a s', Runs x s a s' ↔ P s a s') (f : α → VerifyM β) (s : VState) (b : β)
    (s' : VState) : Runs (x >>= f) s b s' ↔ ∃ a s1, P s a s1 ∧ Runs (f a) s1 b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨a, s1, h1, h2⟩; exact ⟨a, s1, (hx _ _ _).mp h1, h2⟩
  · rintro ⟨a, s1, h1, h2⟩; exact ⟨a, s1, (hx _ _ _).mpr h1, h2⟩

theorem runs_bind_round {β : Type} (O : Rel3Oracles) (degree : Nat) (target : Fp3)
    (err : RejectCode) (f : Fp3 × Fp3 → VerifyM β) (s : VState) (b : β) (s' : VState) :
    Runs (round O degree target err >>= f) s b s'
      ↔ ∃ vr s1, RoundSpec O degree target s vr s1 ∧ Runs (f vr) s1 b s' :=
  runs_bind_of (fun _ _ _ => runs_round _ _ _ _ _ _ _) f s b s'

theorem runs_bind_rounds {β : Type} (O : Rel3Oracles) (n degree : Nat) (start : Fp3)
    (err : RejectCode) (f : Fp3 × List Fp3 → VerifyM β) (s : VState) (b : β) (s' : VState) :
    Runs (rounds O n degree start err >>= f) s b s'
      ↔ ∃ tr s1, RoundsSpec O n degree start s tr s1 ∧ Runs (f tr) s1 b s' :=
  runs_bind_of (fun _ _ _ => runs_rounds _ _ _ _ _ _ _ _) f s b s'

theorem runs_bind_iterM {α β γ : Type} (f : α → β → VerifyM β)
    (R : α → β → VState → β → VState → Prop)
    (h : ∀ a b s b' s', Runs (f a b) s b' s' ↔ R a b s b' s') (l : List α) (b0 : β)
    (g : β → VerifyM γ) (s : VState) (out : γ) (s' : VState) :
    Runs (iterM f l b0 >>= g) s out s' ↔ ∃ b s1, Iter R l b0 s b s1 ∧ Runs (g b) s1 out s' :=
  runs_bind_of (fun _ _ _ => runs_iterM f R h l b0 _ _ _) g s out s'

/-! ### Libra-masked symbolic sumcheck -/

/-- **One Libra-masked sumcheck cube.** The zerocheck point `z` and the constraint batching
coefficients `ls` are squeezed first; the masked sum `g` is read and absorbed together with the
variable count; `ρ` is squeezed; `vars` rounds of degree `degree` run from `ρ · g`; the view
evaluations `vs` (the last one is the Libra mask evaluation) are read and absorbed; and the final
symbolic equation `Σ_j λ_j C_j(r) + ρ · g_r = target` holds, where each `C_j` is the descriptor
AST evaluated by `evalAst` (challenges, public scalars and `PublicHorner` included). -/
def SumcheckSpec (O : Rel3Oracles) (sc : SumcheckDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (s : VState) (out : List Claim) (s' : VState) : Prop :=
  let zs := squeezeList O sc.vars s.tr
  let ls := squeezeList O sc.constraints.length zs.2
  ∃ g c, field s.cur = .ok (g, c) ∧
    let rho := (ls.2.absorbBytes O.hFs (natLE 4 sc.vars ++ encodeFp3Bytes g)).squeezeFp3 O.hFs
    ∃ tr s1, RoundsSpec O sc.vars sc.degree (rho.1.mul g) ⟨rho.2, c⟩ tr s1 ∧
      ∃ vs c', readN (sc.views.length + 1) field s1.cur = .ok (vs, c') ∧
        (scLhs sc ch pubIn zs.1 ls.1 tr.2 vs).add (rho.1.mul (atF vs sc.views.length)) = tr.1 ∧
        out = scClaims sc tr.2 vs ∧
        s' = ⟨s1.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes), c'⟩

theorem runs_checkSumcheck (O : Rel3Oracles) (sc : SumcheckDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (s : VState) (out : List Claim) (s' : VState) :
    Runs (checkSumcheck O sc ch pubIn) s out s' ↔ SumcheckSpec O sc ch pubIn s out s' := by
  unfold checkSumcheck SumcheckSpec
  simp only [runs_bind_squeezeN, runs_bind_read, runs_bind_absorb, runs_bind_squeeze,
    runs_bind_rounds, runs_bind_absorbFields, runs_bind_need, runs_pure, beq_iff_eq]

/-! ### Masked fractional GKR -/

/-- **One masked GKR layer `k ≥ 1`.** `α` is squeezed, the Libra sum `G_sum` read and absorbed,
`λ` squeezed; `k` degree-3 rounds run from `n + α d + λ G_sum`, where `(n, d)` is the previous
layer's children pair mixed at the branch challenge; the five values `(n_l, d_l, n_r, d_r, g_r)`
are read and absorbed and satisfy `eq(r, pt) (n' + α d') + λ g_r = target` with `(n', d')` the
fraction sum; the next branch challenge is squeezed and the Libra claim on `g_r` recorded. -/
def GkrLayerSpec (O : Rel3Oracles) (b : Batch) (k : Nat) (st : GkrLoop) (s : VState)
    (st' : GkrLoop) (s' : VState) : Prop :=
  let alpha := s.tr.squeezeFp3 O.hFs
  ∃ gs c, readN 1 field s.cur = .ok (gs, c) ∧
    let lam := (alpha.2.absorbBytes O.hFs (gs.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs
    ∃ tp s1, RoundsSpec O k 3
        (((mix (atF st.children 0) (atF st.children 2) st.br).add
            (alpha.1.mul (mix (atF st.children 1) (atF st.children 3) st.br))).add
          (lam.1.mul (atF gs 0))) ⟨lam.2, c⟩ tp s1 ∧
      ∃ children c', readN 5 field s1.cur = .ok (children, c') ∧
        ((eqEval st.r tp.2).mul ((frac children).1.add (alpha.1.mul (frac children).2))).add
            (lam.1.mul (atF children 4)) = tp.1 ∧
        let br := (s1.tr.absorbBytes O.hFs (children.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs
        st' = ⟨children, br.1, br.1 :: tp.2,
          ⟨b.aux, atF children 4,
            sparse ((weights tp.2 3).map (fun (i,w) => (2*(k-1)*k+i,w)))⟩ :: st.cs⟩ ∧
        s' = ⟨br.2, c'⟩

theorem runs_gkrLayer (O : Rel3Oracles) (b : Batch) (k : Nat) (st : GkrLoop) (s : VState)
    (st' : GkrLoop) (s' : VState) :
    Runs (gkrLayer O b k st) s st' s' ↔ GkrLayerSpec O b k st s st' s' := by
  unfold gkrLayer GkrLayerSpec
  simp only [runs_bind_squeeze, runs_bind_absorbFields, runs_bind_rounds, runs_bind_need,
    runs_pure, beq_iff_eq]

/-- **One masked fractional-GKR lookup batch.** The root `(num, den)` is read and absorbed with
`num = 0` and `den ≠ 0`; the layer-0 children are read and absorbed and their fraction sum is the
root; after the first branch challenge the masked layers `1 .. height − 1` chain
(`GkrLayerSpec`); the leaf view evaluations are read and absorbed, and the leaf equations
`batchLeaf` (block numerators, `γ − fingerprint` denominators with the `β`-powers of the column
ASTs, cancelling mask pairs and the independent zero-numerator pair) equal the last children pair
mixed at the last branch challenge. The claims handed to the PCS are the views, the two auxiliary
blinder evaluations and the Libra claims of the layers. -/
def BatchSpec (O : Rel3Oracles) (b : Batch) (gamma beta : Fp3) (ch : List (List Fp3))
    (pubIn : PublicInputs) (s : VState) (out : List Claim) (s' : VState) : Prop :=
  ∃ root c0, readN 2 field s.cur = .ok (root, c0) ∧
    (atF root 0 = zero ∧ atF root 1 ≠ zero) ∧
    ∃ children c1, readN 4 field c0 = .ok (children, c1) ∧
      frac children = (atF root 0, atF root 1) ∧
      let br := (((s.tr.absorbBytes O.hFs (root.flatMap encodeFp3Bytes)).absorbBytes O.hFs
        (children.flatMap encodeFp3Bytes)).squeezeFp3 O.hFs)
      ∃ st s1, Iter (GkrLayerSpec O b) ((List.range (b.height - 1)).map (· + 1))
          ⟨children, br.1, [br.1], []⟩ ⟨br.2, c1⟩ st s1 ∧
        ∃ vs c2, readN (b.views.length + 2) field s1.cur = .ok (vs, c2) ∧
          ((batchLeaf b gamma beta ch pubIn st.r vs).num
              = mix (atF st.children 0) (atF st.children 2) st.br ∧
            (batchLeaf b gamma beta ch pubIn st.r vs).den.add
                (one.sub (batchLeaf b gamma beta ch pubIn st.r vs).covered)
              = mix (atF st.children 1) (atF st.children 3) st.br) ∧
          out = batchClaims b st vs (batchLeaf b gamma beta ch pubIn st.r vs) ∧
          s' = ⟨s1.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes), c2⟩

theorem runs_checkBatch (O : Rel3Oracles) (b : Batch) (gamma beta : Fp3) (ch : List (List Fp3))
    (pubIn : PublicInputs) (s : VState) (out : List Claim) (s' : VState) :
    Runs (checkBatch O b gamma beta ch pubIn) s out s' ↔ BatchSpec O b gamma beta ch pubIn s out s' := by
  unfold checkBatch BatchSpec
  simp only [runs_bind_absorbFields, runs_bind_need, runs_bind_squeeze,
    runs_bind_iterM _ _ (runs_gkrLayer O b), runs_pure, beq_iff_eq, bne_iff_ne,
    Bool.and_eq_true]

/-! ### Coset openings, the fold chain and queries -/

/-- **One authenticated coset opening**: 96 raw bytes decode to four canonical `Fp3` values, and
`dep` sibling nodes authenticate `B256_M(0x00 ‖ raw)` at coset index `pos` under `root`. -/
def CosetSpec (O : Rel3Oracles) (root : Bytes) (dep pos : Nat) (s : VState) (v : F3x4)
    (s' : VState) : Prop :=
  ∃ raw c0, take 96 s.cur = .ok (raw, c0) ∧
    ∃ vr c1, liftExcept (Codec.fp3x4.dec raw) c0 = .ok (vr, c1) ∧
      ∃ path c2, readN dep (take 32) c1 = .ok (path, c2) ∧
        cosetRoot O (merkleLeaf O raw) pos path = root ∧ v = vr.1 ∧ s' = ⟨s.tr, c2⟩

theorem runs_readCoset (O : Rel3Oracles) (root : Bytes) (dep pos : Nat) (s : VState) (v : F3x4)
    (s' : VState) : Runs (readCoset O root dep pos) s v s' ↔ CosetSpec O root dep pos s v s' := by
  unfold readCoset CosetSpec
  simp only [runs_bind_read, runs_bind_need, runs_pure, beq_iff_eq]

theorem runs_bind_readCoset {β : Type} (O : Rel3Oracles) (root : Bytes) (dep pos : Nat)
    (f : F3x4 → VerifyM β) (s : VState) (b : β) (s' : VState) :
    Runs (readCoset O root dep pos >>= f) s b s'
      ↔ ∃ v s1, CosetSpec O root dep pos s v s1 ∧ Runs (f v) s1 b s' :=
  runs_bind_of (fun _ _ _ => runs_readCoset _ _ _ _ _ _ _) f s b s'

/-- **Round `i` of a chain sumcheck.** A degree-2 round from the target after the layer
injections of `injectTarget`; after an odd round that is not the last, the next fold root is read
and absorbed. -/
def ChainRoundSpec (O : Rel3Oracles) (n : Nat) (injects : List Injection) (ip : List Fp3)
    (i : Nat) (a : ChainAcc) (s : VState) (a' : ChainAcc) (s' : VState) : Prop :=
  ∃ vr s1, RoundSpec O 2 (injectTarget injects i a.lo a.target) s vr s1 ∧
    (((i % 2 = 1 ∧ i + 1 < n) ∧ ∃ rt c, take 32 s1.cur = .ok (rt, c) ∧
        a' = ⟨vr.1, a.roots ++ [rt], a.rs ++ [vr.2], a.lo.mul (eq1 (atF ip i) vr.2)⟩ ∧
        s' = ⟨s1.tr.absorbBytes O.hFs rt, c⟩) ∨
      (¬ (i % 2 = 1 ∧ i + 1 < n) ∧
        a' = ⟨vr.1, a.roots, a.rs ++ [vr.2], a.lo.mul (eq1 (atF ip i) vr.2)⟩ ∧ s' = s1))

theorem runs_chainRound (O : Rel3Oracles) (n : Nat) (injects : List Injection) (ip : List Fp3)
    (i : Nat) (a : ChainAcc) (s : VState) (a' : ChainAcc) (s' : VState) :
    Runs (chainRound O n injects ip i a) s a' s' ↔ ChainRoundSpec O n injects ip i a s a' s' := by
  unfold chainRound ChainRoundSpec
  simp only [runs_bind_round, runs_ite, runs_bind_read, runs_bind_absorb, runs_pure,
    Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq]

/-- **Injection of one group coset at fold layer `t`**: a group whose injection layer is `t` has
its own coset opened at the same position under its own root and added with its coefficient
`θ^(g+1)`; other groups leave the coset unchanged and read nothing. -/
def InjectCosetSpec (O : Rel3Oracles) (dep pos t : Nat) (g : Injection) (acc : F3x4)
    (s : VState) (acc' : F3x4) (s' : VState) : Prop :=
  (g.layer = t ∧ ∃ v s1, CosetSpec O g.root dep pos s v s1 ∧
      acc' = (acc.1.add (g.coeff.mul v.1), acc.2.1.add (g.coeff.mul v.2.1),
        acc.2.2.1.add (g.coeff.mul v.2.2.1), acc.2.2.2.add (g.coeff.mul v.2.2.2)) ∧ s' = s1) ∨
    (¬ g.layer = t ∧ acc' = acc ∧ s' = s)

theorem runs_injectCoset (O : Rel3Oracles) (dep pos t : Nat) (g : Injection) (acc : F3x4)
    (s : VState) (acc' : F3x4) (s' : VState) :
    Runs (injectCoset O dep pos t g acc) s acc' s' ↔ InjectCosetSpec O dep pos t g acc s acc' s' := by
  unfold injectCoset InjectCosetSpec
  simp only [runs_ite, runs_bind_readCoset, runs_pure, beq_iff_eq]

/-- **Fold layer `t` of one query**, state `(pos, prev)`: the chain coset is authenticated under
`roots[t]` at `pos mod 2^depth`; for `t > 0` its slot `pos / 2^depth` equals the previous fold;
the cosets of the groups injected at layer `t` are added; the next `prev` is the coset-4 fold at
the two challenges of the layer. -/
def FoldStepSpec (O : Rel3Oracles) (n q : Nat) (roots : List Bytes) (injects : List Injection)
    (rs : List Fp3) (t : Nat) (st : Nat × Fp3) (s : VState) (st' : Nat × Fp3) (s' : VState) :
    Prop :=
  ∃ base s1, CosetSpec O (roots[t]?.getD []) (depth n t) (st.1 % 2 ^ depth n t) s base s1 ∧
    (t = 0 ∨ sel4 base (st.1 / 2 ^ depth n t) = st.2) ∧
    ∃ comb s2, Iter (InjectCosetSpec O (depth n t) (st.1 % 2 ^ depth n t) t) injects base s1
        comb s2 ∧
      st' = (st.1 % 2 ^ depth n t,
        fold4 comb (foldXInv ⟨n,q⟩ t (st.1 % 2 ^ depth n t)) (rel3IotaInv.getD 0)
          (atF rs (2*t)) (atF rs (2*t+1))) ∧ s' = s2

theorem runs_foldStep (O : Rel3Oracles) (n q : Nat) (roots : List Bytes)
    (injects : List Injection) (rs : List Fp3) (t : Nat) (st : Nat × Fp3) (s : VState)
    (st' : Nat × Fp3) (s' : VState) :
    Runs (foldStep O n q roots injects rs t st) s st' s'
      ↔ FoldStepSpec O n q roots injects rs t st s st' s' := by
  unfold foldStep FoldStepSpec
  simp only [runs_bind_readCoset, runs_bind_need,
    runs_bind_iterM _ _ (runs_injectCoset O (depth n t) (st.1 % 2 ^ depth n t) t), runs_pure,
    Bool.or_eq_true, beq_iff_eq]

/-- **One query**: the `n / 2` fold layers chain from the squeezed position and the last fold
equals `FINAL`. -/
def QuerySpec (O : Rel3Oracles) (n q : Nat) (roots : List Bytes) (injects : List Injection)
    (rs : List Fp3) (v : Fp3) (p : Nat) (_ : Unit) (s : VState) (_ : Unit) (s' : VState) : Prop :=
  ∃ st s1, Iter (FoldStepSpec O n q roots injects rs) (List.range (n/2)) (p, zero) s st s1 ∧
    st.2 = v ∧ s' = s1

theorem runs_queryCheck (O : Rel3Oracles) (n q : Nat) (roots : List Bytes)
    (injects : List Injection) (rs : List Fp3) (v : Fp3) (p : Nat) (u : Unit) (s : VState)
    (u' : Unit) (s' : VState) :
    Runs (queryCheck O n q roots injects rs v p u) s u' s'
      ↔ QuerySpec O n q roots injects rs v p u s u' s' := by
  unfold queryCheck QuerySpec
  simp only [runs_bind_iterM _ _ (runs_foldStep O n q roots injects rs), runs_need, beq_iff_eq]

/-- **One opening chain** (the standalone Libra opening, or the main chain with injections): `n`
chain rounds from `start`; `FINAL` is read and absorbed with `FINAL · weight(rs) = target`; `q`
positions are squeezed and every query folds to `FINAL`. -/
def ChainSpec (O : Rel3Oracles) (n q : Nat) (root : Bytes) (start : Fp3)
    (injects : List Injection) (ip : List Fp3) (weight : List Fp3 → Fp3) (s s' : VState) : Prop :=
  ∃ a s1, Iter (ChainRoundSpec O n injects ip) (List.range n) ⟨start, [root], [], one⟩ s a s1 ∧
    ∃ final c, readN 1 field s1.cur = .ok (final, c) ∧
      (atF final 0).mul (weight a.rs) = a.target ∧
      Iter (QuerySpec O n q a.roots injects a.rs (atF final 0))
        (squeezePositions O n q (s1.tr.absorbBytes O.hFs (final.flatMap encodeFp3Bytes))).1 ()
        ⟨(squeezePositions O n q (s1.tr.absorbBytes O.hFs (final.flatMap encodeFp3Bytes))).2, c⟩
        () s'

theorem runs_openChain (O : Rel3Oracles) (n q : Nat) (root : Bytes) (start : Fp3)
    (injects : List Injection) (ip : List Fp3) (weight : List Fp3 → Fp3) (s : VState) (u : Unit)
    (s' : VState) :
    Runs (openChain O n q root start injects ip weight) s u s'
      ↔ ChainSpec O n q root start injects ip weight s s' := by
  unfold openChain ChainSpec
  simp only [runs_bind_iterM _ _ (runs_chainRound O n injects ip), runs_bind_absorbFields,
    runs_bind_need, runs_bind_liftT, beq_iff_eq]
  refine exists_congr fun a => exists_congr fun s1 => and_congr_right fun _ =>
    exists_congr fun final => exists_congr fun c => and_congr_right fun _ =>
      and_congr_right fun _ => ?_
  exact runs_iterM _ _ (runs_queryCheck O n q a.roots injects a.rs (atF final 0)) _ _ _ _ _

theorem runs_bind_openChain {β : Type} (O : Rel3Oracles) (n q : Nat) (root : Bytes) (start : Fp3)
    (injects : List Injection) (ip : List Fp3) (weight : List Fp3 → Fp3) (f : Unit → VerifyM β)
    (s : VState) (b : β) (s' : VState) :
    Runs (openChain O n q root start injects ip weight >>= f) s b s'
      ↔ ∃ s1, ChainSpec O n q root start injects ip weight s s1 ∧ Runs (f ()) s1 b s' := by
  rw [runs_bind]
  constructor
  · rintro ⟨u, s1, h1, h2⟩; exact ⟨s1, (runs_openChain _ _ _ _ _ _ _ _ _ _ _).mp h1, h2⟩
  · rintro ⟨s1, h1, h2⟩; exact ⟨(), s1, (runs_openChain _ _ _ _ _ _ _ _ _ _ _).mpr h1, h2⟩

/-! ### Step A, the Libra opening and the injected main chain -/

/-- Per-group batching of the linear claims on group `i`: the claim count is absorbed and one
coefficient per claim squeezed. Nothing is read. -/
def GroupBatchSpec (O : Rel3Oracles) (claims : List Claim) (i : Nat) (s : VState)
    (out : List (Claim × Fp3)) (s' : VState) : Prop :=
  out = (claims.filter (fun c => c.place.group == i)).zip
      (squeezeList O (claims.filter (fun c => c.place.group == i)).length
        (s.tr.absorbBytes O.hFs
          (natLE 4 (claims.filter (fun c => c.place.group == i)).length))).1 ∧
    s' = ⟨(squeezeList O (claims.filter (fun c => c.place.group == i)).length
        (s.tr.absorbBytes O.hFs
          (natLE 4 (claims.filter (fun c => c.place.group == i)).length))).2, s.cur⟩

theorem runs_groupBatch (O : Rel3Oracles) (claims : List Claim) (i : Nat) (s : VState)
    (out : List (Claim × Fp3)) (s' : VState) :
    Runs (groupBatch O claims i) s out s' ↔ GroupBatchSpec O claims i s out s' := by
  unfold groupBatch GroupBatchSpec
  simp only [runs_bind_absorb, runs_bind_squeezeN, runs_pure]

theorem runs_bind_collectM {α β γ : Type} (f : α → VerifyM β)
    (R : α → VState → β → VState → Prop) (h : ∀ a s b s', Runs (f a) s b s' ↔ R a s b s')
    (l : List α) (g : List β → VerifyM γ) (s : VState) (out : γ) (s' : VState) :
    Runs (collectM f l >>= g) s out s' ↔ ∃ bs s1, Collect R l s bs s1 ∧ Runs (g bs) s1 out s' :=
  runs_bind_of (fun _ _ _ => runs_collectM f R h l _ _ _) g s out s'

/-- **The multi-size PCS.** Per-group claim batching; `root_B`, `root_L` and the Libra sum are
read; all group roots, `root_B`, `root_L`, the batched claims `y_g` and the Libra sum are
absorbed; `μ` and `λ` are squeezed. Step A: `n_max` degree-2 rounds from
`λ G_sum + Σ_g μ^g y_g`; the group evaluations `v_g`, the blinding evaluation `v_B` and the Libra
evaluation `e_L` are read and absorbed, and `pcsExpect` (every claim weight evaluated at the
Step-A point) equals the last target. The Libra group is opened by its own chain against
`sparse (weights ip 2)`; `θ` is squeezed; the main chain opens `B` with every group injected at
its layer with coefficient `θ^(g+1)`, against the pure weight `eq(ip, ·)`. -/
def PcsSpec (O : Rel3Oracles) (d : CircuitDesc) (roots : List Bytes) (claims : List Claim)
    (s s' : VState) : Prop :=
  ∃ gs s0, Collect (GroupBatchSpec O claims) (List.range d.groups.length) s gs s0 ∧
    ∃ rootB c1, take 32 s0.cur = .ok (rootB, c1) ∧
    ∃ rootL c2, take 32 c1 = .ok (rootL, c2) ∧
    ∃ gSum c3, field c2 = .ok (gSum, c3) ∧
      let mu := (((((absorbList O roots s0.tr).absorbBytes O.hFs rootB).absorbBytes O.hFs
        rootL).absorbBytes O.hFs
          ((gs.map (fun cs => sum (cs.map (fun (c,m) => m.mul c.value)))).flatMap
            encodeFp3Bytes)).absorbBytes O.hFs (encodeFp3Bytes gSum)).squeezeFp3 O.hFs
      let lam := mu.2.squeezeFp3 O.hFs
      ∃ ti s1, RoundsSpec O d.nMax 2 (pcsStart gs mu.1 lam.1 gSum) ⟨lam.2, c3⟩ ti s1 ∧
        ∃ vs c4, readN (d.groups.length + 2) field s1.cur = .ok (vs, c4) ∧
          pcsExpect d gs mu.1 lam.1 ti.2 vs = ti.1 ∧
          ∃ s2, ChainSpec O (libraBits d) d.queries rootL (atF vs (d.groups.length+1)) [] []
              (sparse (weights ti.2 2))
              ⟨s1.tr.absorbBytes O.hFs (vs.flatMap encodeFp3Bytes), c4⟩ s2 ∧
            ChainSpec O d.nMax d.queries rootB (atF vs d.groups.length)
              (pcsInjects d roots (s2.tr.squeezeFp3 O.hFs).1 vs) ti.2 (eqEval ti.2)
              ⟨(s2.tr.squeezeFp3 O.hFs).2, s2.cur⟩ s'

theorem runs_checkPcs (O : Rel3Oracles) (d : CircuitDesc) (roots : List Bytes)
    (claims : List Claim) (s : VState) (u : Unit) (s' : VState) :
    Runs (checkPcs O d roots claims) s u s' ↔ PcsSpec O d roots claims s s' := by
  unfold checkPcs PcsSpec
  simp only [runs_bind_collectM _ _ (runs_groupBatch O claims), runs_bind_read,
    runs_bind_absorbAll, runs_bind_absorb, runs_bind_squeeze, runs_bind_rounds,
    runs_bind_absorbFields, runs_bind_need, runs_bind_openChain, runs_openChain, beq_iff_eq]

/-! ### The body -/

def BatchesStep (O : Rel3Oracles) (gamma beta : Fp3) (ch : List (List Fp3))
    (pubIn : PublicInputs) (b : Batch) (claims : List Claim) (s : VState) (claims' : List Claim)
    (s' : VState) : Prop :=
  ∃ cs s1, BatchSpec O b gamma beta ch pubIn s cs s1 ∧ claims' = claims ++ cs ∧ s' = s1

/-- **All GKR batches**: none, or `γ` and `β` squeezed once and every batch checked in descriptor
order under that pair. -/
def BatchesSpec (O : Rel3Oracles) (d : CircuitDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (s : VState) (out : List Claim) (s' : VState) : Prop :=
  (d.batches.isEmpty = true ∧ out = [] ∧ s' = s) ∨
    (¬ d.batches.isEmpty = true ∧
      Iter (BatchesStep O (s.tr.squeezeFp3 O.hFs).1
          ((s.tr.squeezeFp3 O.hFs).2.squeezeFp3 O.hFs).1 ch pubIn) d.batches []
        ⟨((s.tr.squeezeFp3 O.hFs).2.squeezeFp3 O.hFs).2, s.cur⟩ out s')

theorem runs_checkBatches (O : Rel3Oracles) (d : CircuitDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (s : VState) (out : List Claim) (s' : VState) :
    Runs (checkBatches O d ch pubIn) s out s' ↔ BatchesSpec O d ch pubIn s out s' := by
  unfold checkBatches BatchesSpec
  simp only [runs_ite, runs_pure, runs_bind_squeeze]
  refine or_congr Iff.rfl (and_congr_right fun _ => ?_)
  refine runs_iterM _ _ (fun b claims s cl' s' => ?_) _ _ _ _ _
  unfold BatchesStep
  simp only [runs_bind_of (fun _ _ _ => runs_checkBatch O b _ _ ch pubIn _ _ _), runs_pure]

def SumchecksStep (O : Rel3Oracles) (ch : List (List Fp3)) (pubIn : PublicInputs)
    (sc : SumcheckDesc) (claims : List Claim) (s : VState) (claims' : List Claim) (s' : VState) :
    Prop :=
  ∃ cs s1, SumcheckSpec O sc ch pubIn s cs s1 ∧ claims' = claims ++ cs ∧ s' = s1

theorem runs_checkSumchecks (O : Rel3Oracles) (d : CircuitDesc) (ch : List (List Fp3))
    (pubIn : PublicInputs) (claims : List Claim) (s : VState) (out : List Claim) (s' : VState) :
    Runs (checkSumchecks O d ch pubIn claims) s out s'
      ↔ Iter (SumchecksStep O ch pubIn) d.sumchecks claims s out s' := by
  unfold checkSumchecks
  refine runs_iterM _ _ (fun sc claims s cl' s' => ?_) _ _ _ _ _
  unfold SumchecksStep
  simp only [runs_bind_of (fun _ _ _ => runs_checkSumcheck O sc ch pubIn _ _ _), runs_pure]

/-- **The typed body relation of Relation 2** (descriptor versions 1 and 2). From the state `s`
(initial transcript, cursor at the start of the used body) to `s'`:

1. `circuit_root`, `stmt_digest` and the `G` group roots are read;
2. the transcript absorbs the header, the two digests and, when the descriptor declares public
   inputs, the canonical `FPN2PUB\0` bytes (`preludeAbsorb`);
3. the multi-phase schedule `phaseSchedule` absorbs each phase's roots and squeezes its
   challenges;
4. every GKR batch (`BatchesSpec`) and every sumcheck (`SumchecksStep`) holds under those
   challenges and the decoded public inputs, in descriptor order, accumulating linear claims;
5. the multi-size PCS (`PcsSpec`) opens all claims. -/
def BodySpec (O : Rel3Oracles) (d : CircuitDesc) (header rawPub : Bytes) (pubIn : PublicInputs)
    (s s' : VState) : Prop :=
  ∃ circuit c0, take 32 s.cur = .ok (circuit, c0) ∧
  ∃ stmt c1, take 32 c0 = .ok (stmt, c1) ∧
  ∃ roots c2, readN d.groups.length (take 32) c1 = .ok (roots, c2) ∧
    ∃ claimsG s1, BatchesSpec O d
        (phaseSchedule O d.phases roots (preludeAbsorb O d header circuit stmt rawPub s.tr)).1
        pubIn
        ⟨(phaseSchedule O d.phases roots (preludeAbsorb O d header circuit stmt rawPub s.tr)).2,
          c2⟩ claimsG s1 ∧
      ∃ claims s2, Iter (SumchecksStep O
          (phaseSchedule O d.phases roots
            (preludeAbsorb O d header circuit stmt rawPub s.tr)).1 pubIn)
          d.sumchecks claimsG s1 claims s2 ∧
        PcsSpec O d roots claims s2 s'

theorem runs_verifyBody (O : Rel3Oracles) (d : CircuitDesc) (header rawPub : Bytes)
    (pubIn : PublicInputs) (s : VState) (u : Unit) (s' : VState) :
    Runs (verifyBody O d header rawPub pubIn) s u s' ↔ BodySpec O d header rawPub pubIn s s' := by
  unfold verifyBody BodySpec
  simp only [runs_bind_read, runs_bind_modify, runs_bind_liftT,
    runs_bind_of (fun _ _ _ => runs_checkBatches O d _ pubIn _ _ _),
    runs_bind_of (fun _ _ _ => runs_checkSumchecks O d _ pubIn _ _ _ _), runs_checkPcs]

/-! ## Policy, pins and the byte-level entry point -/

structure Oracles extends Rel3Oracles where
  /-- BLAKE2b-256 with personalization FPN2-CDESC-v2 followed by three zero bytes. -/
  hDesc : ByteArray → ByteArray

structure Policy where
  profile : Option Bytes := none
  circuit : Option Bytes := none
  statement : Option Bytes := none
  xRoot : Option Bytes := none
  allowReduced : Bool := false

inductive Reject where
  | wire (code : RejectCode)
  | stmtUnpinned
  | stmtPinned
  | xRootPinned
  deriving DecidableEq, Repr

def Reject.toString : Reject → String
  | .wire code => code.toString
  | .stmtUnpinned => "E_STMT_UNPINNED"
  | .stmtPinned => "E_STMT_PINNED"
  | .xRootPinned => "E_X_ROOT_PINNED"

structure Accepted where
  profileId : Bytes
  circuitRoot : Bytes
  stmtDigest : Bytes
  bodyUsed : Nat
  containerBytes : Nat
  deriving Repr

def checkPins (O : Oracles) (p : Policy) (raw desc : ByteArray) :
    Except Reject (Bytes × Bytes) :=
  if p.xRoot.isSome then .error .xRootPinned else
  match p.circuit with
  | none => .error (.wire .E_CIRCUIT_UNPINNED)
  | some expected =>
    if toBytes (O.hDesc desc) != expected then .error (.wire .E_CIRCUIT_PINNED) else
    match p.statement with
    | none => .error .stmtUnpinned
    | some stmt =>
      if raw.size < headerLen + 64 then .error (.wire .E_LENGTH)
      else if toBytes (raw.extract headerLen (headerLen+32)) != toBytes (O.hDesc desc) then
        .error (.wire .E_CIRCUIT_PINNED)
      else if toBytes (raw.extract (headerLen+32) (headerLen+64)) != stmt then .error .stmtPinned
      else .ok (toBytes (O.hDesc desc), stmt)

def standardFloor (d : CircuitDesc) :=
  if d.version ≥ descVersionV2 then minStandardQueriesV2 else minStandardQueries

def zeroPadding (raw : ByteArray) (start : Nat) : Bool :=
  (raw.extract start raw.size).data.all (· == 0)

/-- Canonical public inputs: decoded from `FPN2PUB\0` bytes with the declared counts when the
descriptor declares any, and empty bytes otherwise. -/
def checkPublic (d : CircuitDesc) (rawPub : ByteArray) : Except Reject PublicInputs :=
  if d.nPublicVals > 0 || d.nPublicSeqs > 0 then
    match decodePublicInputs rawPub with
    | .error e => .error (.wire e)
    | .ok pi =>
      if pi.vals.length != d.nPublicVals || pi.seqs.length != d.nPublicSeqs then
        .error .stmtPinned
      else .ok pi
  else if rawPub.size != 0 then .error .stmtPinned else .ok ⟨[], []⟩

/-- Run the body verifier from the initial transcript over exactly the used body bytes; every
byte must be consumed. -/
def runBody (O : Oracles) (d : CircuitDesc) (hdr rawPub : Bytes) (pubIn : PublicInputs)
    (body : ByteArray) : Except Reject Unit :=
  match verifyBody O.toRel3Oracles d hdr rawPub pubIn (Fpn2Transcript.init O.hFs labelV2)
      ⟨body, 0⟩ with
  | .error e => .error (.wire e)
  | .ok (_, cursor) => if cursor.remaining != 0 then .error (.wire .E_LENGTH) else .ok ()

def finishBody (O : Oracles) (hdr : Bytes) (raw rawPub : ByteArray)
    (d : CircuitDesc) (result : Accepted) : Except Reject Accepted :=
  match checkPublic d rawPub with
  | .error e => .error e
  | .ok pubIn =>
    match runBody O d hdr (toBytes rawPub) pubIn
        (raw.extract headerLen (headerLen + bodyUsed d)) with
    | .error e => .error e
    | .ok _ => .ok result

def verifyDecoded (O : Oracles) (hdr : Bytes) (raw rawPub : ByteArray)
    (p : Fpn2Profile) (d : CircuitDesc) (result : Accepted) : Except Reject Accepted :=
  if p.securityTier == .standard && d.queries < standardFloor d then .error (.wire .E_REDUCED_SECURITY)
  else if headerLen + bodyUsed d > raw.size then .error (.wire .E_LENGTH)
  else if !zeroPadding raw (headerLen + bodyUsed d) then .error (.wire .E_PADDING)
  else finishBody O hdr raw rawPub d result

def checkHeader (pol : Policy) (raw : ByteArray) : Except Reject Fpn2Profile :=
  match parseHeader (raw.extract 0 headerLen) with
  | .error e => .error (.wire e)
  | .ok hdr =>
    match lookupProfile hdr.profileId with
    | none => .error (.wire .E_PROFILE_ID)
    | some p =>
      if (match pol.profile with
          | some id => id != hdr.profileId
          | none => false) then .error (.wire .E_PROFILE_PINNED)
      else if p.relation != .llmInferenceV2 then .error (.wire .E_PROFILE_ID)
      else if p.securityTier == .reduced && !pol.allowReduced then
        .error (.wire .E_REDUCED_SECURITY)
      else if raw.size != p.containerBytes then .error (.wire .E_LENGTH)
      else .ok p

def verifyBytesRel2WithPublic (O : Oracles) (pol : Policy) (raw rawDesc rawPub : ByteArray) : Except Reject Accepted :=
  (checkHeader pol raw).bind fun p =>
    (checkPins O pol raw rawDesc).bind fun (root, stmt) =>
      ((decodeCircuitDesc rawDesc).mapError .wire).bind fun d =>
        let hdr := toBytes (raw.extract 0 headerLen)
        verifyDecoded O hdr raw rawPub p d
          ⟨(hdr.drop 8).take 32, root, stmt, bodyUsed d, p.containerBytes⟩

def verifyBytesRel2 (O : Oracles) (pol : Policy) (raw rawDesc : ByteArray) : Except Reject Accepted :=
  verifyBytesRel2WithPublic O pol raw rawDesc ByteArray.empty

theorem verifyBytesRel2WithPublic_pin_before_decode {O pol raw rawDesc rawPub p e}
    (h : checkHeader pol raw = .ok p) (pin : checkPins O pol raw rawDesc = .error e) :
    verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .error e := by
  simp [verifyBytesRel2WithPublic, h, pin, Except.bind]

theorem verifyBytesRel2_pin_before_decode {O pol raw rawDesc p e}
    (h : checkHeader pol raw = .ok p) (pin : checkPins O pol raw rawDesc = .error e) :
    verifyBytesRel2 O pol raw rawDesc = .error e :=
  verifyBytesRel2WithPublic_pin_before_decode h pin

private theorem verifiedDecoded {O hdr raw rawPub p d result accepted}
    (h : verifyDecoded O hdr raw rawPub p d result = .ok accepted) :
    (p.securityTier = .standard → standardFloor d ≤ d.queries) ∧
    zeroPadding raw (headerLen + bodyUsed d) = true := by
  by_cases floor : p.securityTier == .standard && d.queries < standardFloor d
  · rw [verifyDecoded, if_pos floor] at h
    contradiction
  by_cases fits : headerLen + bodyUsed d > raw.size
  · rw [verifyDecoded, if_neg floor, if_pos fits] at h
    contradiction
  by_cases pad : zeroPadding raw (headerLen + bodyUsed d) = true
  · refine ⟨?_, pad⟩
    intro tier
    simp [tier] at floor
    omega
  · have bad : (!zeroPadding raw (headerLen + bodyUsed d)) = true := by simpa using pad
    rw [verifyDecoded, if_neg floor, if_neg fits, if_pos bad] at h
    contradiction

theorem verifyBytesRel2WithPublic_accept_props {O pol raw rawDesc rawPub result}
    (h : verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok result) :
    ∃ p d, checkHeader pol raw = .ok p ∧ decodeCircuitDesc rawDesc = .ok d ∧
      (p.securityTier = .standard → standardFloor d ≤ d.queries) ∧
      zeroPadding raw (headerLen + bodyUsed d) = true ∧
      phaseGroupCount d = d.groups.length ∧ phaseShape d = true ∧ descBounds d = true := by
  unfold verifyBytesRel2WithPublic at h
  cases hp : checkHeader pol raw with
  | error e => simp [hp, Except.bind] at h
  | ok p =>
    cases hk : checkPins O pol raw rawDesc with
    | error e => simp [hp, hk, Except.bind] at h
    | ok pins =>
      cases pins with
      | mk root stmt =>
        cases hd : decodeCircuitDesc rawDesc with
        | error e => simp [hp, hk, hd, Except.bind, Except.mapError] at h
        | ok d =>
          simp only [hp, hk, hd, Except.bind, Except.mapError] at h
          have hdec := verifiedDecoded h
          have hph := decodeCircuitDesc_sound_phases hd
          have hbd := decodeCircuitDesc_sound_bounds hd
          exact ⟨p, d, rfl, rfl, hdec.1, hdec.2, hph.1, hph.2, hbd⟩

private theorem verifiedBytes {O pol raw rawDesc result}
    (h : verifyBytesRel2 O pol raw rawDesc = .ok result) :
    ∃ p d, checkHeader pol raw = .ok p ∧ decodeCircuitDesc rawDesc = .ok d ∧
      (p.securityTier = .standard → standardFloor d ≤ d.queries) ∧
      zeroPadding raw (headerLen + bodyUsed d) = true := by
  obtain ⟨p, d, hp, hd, hfl, hpad, _, _, _⟩ := verifyBytesRel2WithPublic_accept_props h
  exact ⟨p, d, hp, hd, hfl, hpad⟩

theorem verifyBytesRel2_v2_requires_q128 {O pol raw rawDesc result p d}
    (h : verifyBytesRel2 O pol raw rawDesc = .ok result)
    (hp : checkHeader pol raw = .ok p) (tier : p.securityTier = .standard)
    (hd : decodeCircuitDesc rawDesc = .ok d) (v : d.version = 2) : 128 ≤ d.queries := by
  obtain ⟨p',d',hp',hd',floor,_⟩ := verifiedBytes h
  rw [hp] at hp'
  rw [hd] at hd'
  cases hp'
  cases hd'
  simpa [standardFloor, descVersionV2, minStandardQueriesV2, v] using floor tier

theorem verifyBytesRel2_zero_padding {O pol raw rawDesc result d}
    (h : verifyBytesRel2 O pol raw rawDesc = .ok result)
    (hd : decodeCircuitDesc rawDesc = .ok d) :
    zeroPadding raw (headerLen + bodyUsed d) = true := by
  obtain ⟨_,d',_,hd',_,pad⟩ := verifiedBytes h
  rw [hd] at hd'
  cases hd'
  exact pad


/-! ## The typed verification predicate `Rel2TypedVerify` and the refinement theorem -/

/-- **Header and profile** (normative checks 1–9): the first 64 bytes parse as an `FPN2` header
whose profile id is registered; the caller's profile pin, when given, equals that id; the profile
is a relation-2 profile; a `REDUCED` profile needs the explicit opt-in; the container has exactly
`C_p` bytes. -/
def HeaderSpec (pol : Policy) (raw : ByteArray) (p : Fpn2Profile) : Prop :=
  ∃ hdr, parseHeader (raw.extract 0 headerLen) = .ok hdr ∧
    lookupProfile hdr.profileId = some p ∧
    (∀ id, pol.profile = some id → id = hdr.profileId) ∧
    p.relation = .llmInferenceV2 ∧
    (p.securityTier = .reduced → pol.allowReduced = true) ∧
    raw.size = p.containerBytes

theorem checkHeader_ok_iff (pol : Policy) (raw : ByteArray) (p : Fpn2Profile) :
    checkHeader pol raw = .ok p ↔ HeaderSpec pol raw p := by
  unfold checkHeader HeaderSpec
  cases hh : parseHeader (raw.extract 0 headerLen) with
  | error e => simp
  | ok hdr =>
    cases hl : lookupProfile hdr.profileId with
    | none => simp [hl]
    | some p' =>
      cases hpin : pol.profile with
      | none =>
        by_cases h1 : p'.relation = .llmInferenceV2 <;>
        by_cases h2 : p'.securityTier = .reduced <;>
        by_cases h3 : pol.allowReduced = true <;>
        by_cases h4 : raw.size = p'.containerBytes <;>
        simp [hl, h1, h2, h3, h4] <;>
        first
        | (rintro rfl; simp_all)
        | (constructor <;> (try rintro rfl) <;> simp_all)
      | some id =>
        by_cases h0 : id = hdr.profileId <;>
        by_cases h1 : p'.relation = .llmInferenceV2 <;>
        by_cases h2 : p'.securityTier = .reduced <;>
        by_cases h3 : pol.allowReduced = true <;>
        by_cases h4 : raw.size = p'.containerBytes <;>
        simp [hl, h0, h1, h2, h3, h4] <;>
        first
        | (rintro rfl; simp_all)
        | (constructor <;> (try rintro rfl) <;> simp_all)

/-- **Pin-before-decode** (check 13): no `x_root` pin; the caller's circuit pin is the digest of
the supplied descriptor and equals `BODY.circuit_root`; the caller's statement pin equals
`BODY.stmt_digest`. -/
def PinSpec (O : Oracles) (pol : Policy) (raw rawDesc : ByteArray) (root stmt : Bytes) : Prop :=
  pol.xRoot = none ∧ root = toBytes (O.hDesc rawDesc) ∧ pol.circuit = some root ∧
    pol.statement = some stmt ∧ headerLen + 64 ≤ raw.size ∧
    toBytes (raw.extract headerLen (headerLen+32)) = root ∧
    toBytes (raw.extract (headerLen+32) (headerLen+64)) = stmt

theorem checkPins_ok_iff (O : Oracles) (pol : Policy) (raw rawDesc : ByteArray)
    (root stmt : Bytes) :
    checkPins O pol raw rawDesc = .ok (root, stmt) ↔ PinSpec O pol raw rawDesc root stmt := by
  unfold PinSpec
  cases hx : pol.xRoot with
  | some x =>
    have hval : checkPins O pol raw rawDesc = .error .xRootPinned := by simp [checkPins, hx]
    rw [hval]
    constructor
    · intro h; cases h
    · rintro ⟨h, _⟩; cases h
  | none =>
    cases hc : pol.circuit with
    | none =>
      have hval : checkPins O pol raw rawDesc = .error (.wire .E_CIRCUIT_UNPINNED) := by
        simp [checkPins, hx, hc]
      rw [hval]
      constructor
      · intro h; cases h
      · rintro ⟨_, _, h, _⟩; cases h
    | some expected =>
      by_cases h1 : toBytes (O.hDesc rawDesc) = expected
      · subst h1
        cases hs : pol.statement with
        | none =>
          have hval : checkPins O pol raw rawDesc = .error .stmtUnpinned := by
            simp [checkPins, hx, hc, hs]
          rw [hval]
          constructor
          · intro h; cases h
          · rintro ⟨_, _, _, h, _⟩; cases h
        | some st =>
          by_cases h2 : raw.size < headerLen + 64
          · have hval : checkPins O pol raw rawDesc = .error (.wire .E_LENGTH) := by
              simp [checkPins, hx, hc, hs, h2]
            rw [hval]
            constructor
            · intro h; cases h
            · rintro ⟨_, _, _, _, h, _⟩; omega
          · by_cases h3 : toBytes (raw.extract headerLen (headerLen+32)) = toBytes (O.hDesc rawDesc)
            · by_cases h4 : toBytes (raw.extract (headerLen+32) (headerLen+64)) = st
              · have hval : checkPins O pol raw rawDesc = .ok (toBytes (O.hDesc rawDesc), st) := by
                  simp [checkPins, hx, hc, hs, h2, h3, h4]
                rw [hval]
                constructor
                · intro h
                  injection h with h
                  injection h with e1 e2
                  subst e1 e2
                  exact ⟨rfl, rfl, rfl, rfl, by omega, h3, h4⟩
                · rintro ⟨_, rfl, _, e2, _, _, _⟩
                  rw [Option.some.inj e2]
              · have hval : checkPins O pol raw rawDesc = .error .stmtPinned := by
                  simp [checkPins, hx, hc, hs, h2, h3, h4]
                rw [hval]
                constructor
                · intro h; cases h
                · rintro ⟨_, _, _, e2, _, _, h⟩
                  exact (h4 (h.trans (Option.some.inj e2).symm)).elim
            · have hval : checkPins O pol raw rawDesc = .error (.wire .E_CIRCUIT_PINNED) := by
                simp [checkPins, hx, hc, hs, h2, h3]
              rw [hval]
              constructor
              · intro h; cases h
              · rintro ⟨_, rfl, _, _, _, h, _⟩; exact absurd h h3
      · have hval : checkPins O pol raw rawDesc = .error (.wire .E_CIRCUIT_PINNED) := by
          simp [checkPins, hx, hc, h1]
        rw [hval]
        constructor
        · intro h; cases h
        · rintro ⟨_, rfl, e1, _⟩
          exact (h1 (Option.some.inj e1).symm).elim

/-- **Canonical public inputs** (`FPN2PUB\0`): when the descriptor declares public scalars or
sequences, `rawPub` decodes canonically (magic, canonical `< P` limbs, no trailing bytes) with
exactly the declared counts; otherwise `rawPub` is empty and there are no public inputs. -/
def PublicSpec (d : CircuitDesc) (rawPub : ByteArray) (pubIn : PublicInputs) : Prop :=
  ((0 < d.nPublicVals ∨ 0 < d.nPublicSeqs) ∧ decodePublicInputs rawPub = .ok pubIn ∧
      pubIn.vals.length = d.nPublicVals ∧ pubIn.seqs.length = d.nPublicSeqs) ∨
    (¬ (0 < d.nPublicVals ∨ 0 < d.nPublicSeqs) ∧ rawPub.size = 0 ∧ pubIn = ⟨[], []⟩)

theorem checkPublic_ok_iff (d : CircuitDesc) (rawPub : ByteArray) (pubIn : PublicInputs) :
    checkPublic d rawPub = .ok pubIn ↔ PublicSpec d rawPub pubIn := by
  unfold checkPublic PublicSpec
  by_cases hp : 0 < d.nPublicVals ∨ 0 < d.nPublicSeqs
  · have hc : (decide (d.nPublicVals > 0) || decide (d.nPublicSeqs > 0)) = true := by
      simpa using hp
    rw [if_pos hc]
    cases hd : decodePublicInputs rawPub with
    | error e => simp [hp]
    | ok pi =>
      by_cases h1 : pi.vals.length = d.nPublicVals <;>
      by_cases h2 : pi.seqs.length = d.nPublicSeqs <;>
      simp [hp, h1, h2] <;>
      (intro h; subst h; simp_all)
  · have hc : ¬ (decide (d.nPublicVals > 0) || decide (d.nPublicSeqs > 0)) = true := by
      simpa using hp
    rw [if_neg hc]
    by_cases h1 : rawPub.size = 0
    · have hb : ¬ (rawPub.size != 0) = true := by simp [h1]
      rw [if_neg hb]
      constructor
      · intro h; cases h; exact Or.inr ⟨hp, h1, rfl⟩
      · rintro (⟨h, _⟩ | ⟨_, _, rfl⟩)
        · exact absurd h hp
        · rfl
    · have hb : (rawPub.size != 0) = true := by simpa using h1
      rw [if_pos hb]
      constructor
      · intro h; cases h
      · rintro (⟨h, _⟩ | ⟨_, h, _⟩)
        · exact absurd h hp
        · exact absurd h h1

/-- **The body accepts**: from the initial transcript `init(LABEL_V2)` and the cursor at the
start of the used body bytes, `BodySpec` holds and ends with every used byte consumed. -/
def Rel2BodyVerify (O : Oracles) (d : CircuitDesc) (hdr rawPub : Bytes) (pubIn : PublicInputs)
    (body : ByteArray) : Prop :=
  ∃ sF, BodySpec O.toRel3Oracles d hdr rawPub pubIn
      ⟨Fpn2Transcript.init O.hFs labelV2, ⟨body, 0⟩⟩ sF ∧ sF.cur.remaining = 0

theorem runBody_ok_iff (O : Oracles) (d : CircuitDesc) (hdr rawPub : Bytes)
    (pubIn : PublicInputs) (body : ByteArray) (u : Unit) :
    runBody O d hdr rawPub pubIn body = .ok u ↔ Rel2BodyVerify O d hdr rawPub pubIn body := by
  unfold runBody Rel2BodyVerify
  cases hv : verifyBody O.toRel3Oracles d hdr rawPub pubIn (Fpn2Transcript.init O.hFs labelV2)
      ⟨body, 0⟩ with
  | error e =>
    constructor
    · intro h; cases h
    · rintro ⟨sF, hb, _⟩
      have hr := (runs_verifyBody _ _ _ _ _ _ () _).mpr hb
      unfold Runs at hr
      rw [hv] at hr
      cases hr
  | ok r =>
    obtain ⟨⟨u', t'⟩, c'⟩ := r
    by_cases hrem : c'.remaining = 0
    · simp only [hrem, bne_self_eq_false, Bool.false_eq_true, if_false, true_iff]
      exact ⟨⟨t', c'⟩, (runs_verifyBody _ _ _ _ _ ⟨_, _⟩ u' ⟨t', c'⟩).mp hv, hrem⟩
    · have hne : (c'.remaining != 0) = true := by simpa using hrem
      simp only [hne, if_true]
      constructor
      · intro h; cases h
      · rintro ⟨sF, hb, hz⟩
        have hr := (runs_verifyBody _ _ _ _ _ _ () _).mpr hb
        unfold Runs at hr
        rw [hv] at hr
        cases hr
        exact absurd hz hrem

/-- **`Rel2TypedVerify`: the declarative typed verification predicate of Relation 2**
(`LLM_INFERENCE_V2`, descriptor versions 1 and `DESC_VERSION_V2 = 2`). `acc` is the accepted
claim. There are a registered profile `p`, a decoded descriptor `d` and decoded public inputs
`pubIn` such that:

1. `HeaderSpec`: header, registered relation-2 profile, profile pin, tier policy, length `C_p`;
2. `PinSpec`: the circuit pin is the digest of the supplied descriptor bytes and the root carried
   in the body; the statement pin is the digest carried in the body;
3. the descriptor bytes decode canonically to `d` (`decodeCircuitDesc`);
4. under a `STANDARD` profile the query count meets the versioned floor (`72` for version 1,
   `128` for version 2);
5. the used body fits and every byte after it is zero;
6. `PublicSpec`: canonical `FPN2PUB\0` public inputs with the declared counts;
7. `Rel2BodyVerify`: the typed body relation `BodySpec` (multi-phase Fiat–Shamir schedule,
   masked GKR batches, Libra-masked symbolic sumchecks with `PublicHorner`, multi-size
   layer-injection PCS with `Q` coset / fold queries per chain) consumes exactly the used body;
8. the returned claim carries the header's profile id, the two pins, the used body length and
   `C_p`. -/
def Rel2TypedVerify (O : Oracles) (pol : Policy) (raw rawDesc rawPub : ByteArray)
    (acc : Accepted) : Prop :=
  ∃ p d pubIn,
    HeaderSpec pol raw p ∧
    PinSpec O pol raw rawDesc acc.circuitRoot acc.stmtDigest ∧
    decodeCircuitDesc rawDesc = .ok d ∧
    (p.securityTier = .standard → standardFloor d ≤ d.queries) ∧
    headerLen + bodyUsed d ≤ raw.size ∧
    zeroPadding raw (headerLen + bodyUsed d) = true ∧
    PublicSpec d rawPub pubIn ∧
    Rel2BodyVerify O d (toBytes (raw.extract 0 headerLen)) (toBytes rawPub) pubIn
      (raw.extract headerLen (headerLen + bodyUsed d)) ∧
    acc.profileId = ((toBytes (raw.extract 0 headerLen)).drop 8).take 32 ∧
    acc.bodyUsed = bodyUsed d ∧ acc.containerBytes = p.containerBytes

theorem finishBody_ok_iff (O : Oracles) (hdr : Bytes) (raw rawPub : ByteArray) (d : CircuitDesc)
    (result acc : Accepted) :
    finishBody O hdr raw rawPub d result = .ok acc ↔
      (∃ pubIn, PublicSpec d rawPub pubIn ∧
        Rel2BodyVerify O d hdr (toBytes rawPub) pubIn
          (raw.extract headerLen (headerLen + bodyUsed d))) ∧ acc = result := by
  cases hp : checkPublic d rawPub with
  | error e =>
    have hf : finishBody O hdr raw rawPub d result = .error e := by
      simp only [finishBody, hp]
    rw [hf]
    constructor
    · intro h; cases h
    · rintro ⟨⟨pubIn, h1, _⟩, _⟩
      rw [(checkPublic_ok_iff _ _ _).mpr h1] at hp
      cases hp
  | ok pubIn =>
    have hps := (checkPublic_ok_iff _ _ _).mp hp
    cases hb : runBody O d hdr (toBytes rawPub) pubIn
        (raw.extract headerLen (headerLen + bodyUsed d)) with
    | error e =>
      have hf : finishBody O hdr raw rawPub d result = .error e := by
        simp only [finishBody, hp, hb]
      rw [hf]
      constructor
      · intro h; cases h
      · rintro ⟨⟨pubIn', h1, h2⟩, _⟩
        have he := (checkPublic_ok_iff _ _ _).mpr h1
        rw [hp] at he
        cases he
        rw [(runBody_ok_iff _ _ _ _ _ _ ()).mpr h2] at hb
        cases hb
    | ok u =>
      have hf : finishBody O hdr raw rawPub d result = .ok result := by
        simp only [finishBody, hp, hb]
      rw [hf]
      constructor
      · intro h
        cases h
        exact ⟨⟨pubIn, hps, (runBody_ok_iff _ _ _ _ _ _ u).mp hb⟩, rfl⟩
      · rintro ⟨_, rfl⟩
        rfl

theorem verifyDecoded_ok_iff (O : Oracles) (hdr : Bytes) (raw rawPub : ByteArray)
    (p : Fpn2Profile) (d : CircuitDesc) (result acc : Accepted) :
    verifyDecoded O hdr raw rawPub p d result = .ok acc ↔
      (p.securityTier = .standard → standardFloor d ≤ d.queries) ∧
      headerLen + bodyUsed d ≤ raw.size ∧
      zeroPadding raw (headerLen + bodyUsed d) = true ∧
      (∃ pubIn, PublicSpec d rawPub pubIn ∧
        Rel2BodyVerify O d hdr (toBytes rawPub) pubIn
          (raw.extract headerLen (headerLen + bodyUsed d))) ∧ acc = result := by
  unfold verifyDecoded
  by_cases floor : (p.securityTier == .standard && decide (d.queries < standardFloor d)) = true
  · rw [if_pos floor]
    constructor
    · intro h; cases h
    · rintro ⟨hf, _⟩
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq] at floor
      have := hf floor.1
      omega
  · rw [if_neg floor]
    have hfl : p.securityTier = .standard → standardFloor d ≤ d.queries := by
      intro ht
      simp only [Bool.and_eq_true, beq_iff_eq, decide_eq_true_eq, ht, true_and] at floor
      omega
    by_cases fits : headerLen + bodyUsed d > raw.size
    · rw [if_pos fits]
      constructor
      · intro h; cases h
      · rintro ⟨_, h, _⟩; omega
    · rw [if_neg fits]
      by_cases pad : zeroPadding raw (headerLen + bodyUsed d) = true
      · have hpad : ¬ (!zeroPadding raw (headerLen + bodyUsed d)) = true := by simp [pad]
        rw [if_neg hpad, finishBody_ok_iff]
        constructor
        · rintro ⟨h1, h2⟩; exact ⟨hfl, by omega, pad, h1, h2⟩
        · rintro ⟨_, _, _, h1, h2⟩; exact ⟨h1, h2⟩
      · have hpad : (!zeroPadding raw (headerLen + bodyUsed d)) = true := by simpa using pad
        rw [if_pos hpad]
        constructor
        · intro h; cases h
        · rintro ⟨_, _, h, _⟩; exact absurd h pad

/-- **Refinement.** `verifyBytesRel2WithPublic` accepts with claim `acc` exactly when the typed
predicate `Rel2TypedVerify` holds: the executable verifier is sound and complete for it. -/
theorem verifyBytesRel2WithPublic_refines_typed (O : Oracles) (pol : Policy)
    (raw rawDesc rawPub : ByteArray) (acc : Accepted) :
    verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok acc
      ↔ Rel2TypedVerify O pol raw rawDesc rawPub acc := by
  unfold verifyBytesRel2WithPublic Rel2TypedVerify
  cases hp : checkHeader pol raw with
  | error e =>
    constructor
    · intro h; cases h
    · rintro ⟨p, _, _, hh, _⟩
      rw [(checkHeader_ok_iff _ _ _).mpr hh] at hp
      cases hp
  | ok p =>
    have hhs := (checkHeader_ok_iff _ _ _).mp hp
    cases hk : checkPins O pol raw rawDesc with
    | error e =>
      constructor
      · intro h; cases h
      · rintro ⟨_, _, _, _, hpin, _⟩
        rw [(checkPins_ok_iff _ _ _ _ _ _).mpr hpin] at hk
        cases hk
    | ok pins =>
      obtain ⟨root, stmt⟩ := pins
      have hps := (checkPins_ok_iff _ _ _ _ _ _).mp hk
      cases hd : decodeCircuitDesc rawDesc with
      | error e =>
        constructor
        · intro h; cases h
        · rintro ⟨_, _, _, _, _, hd', _⟩; cases hd'
      | ok d =>
        show verifyDecoded O (toBytes (raw.extract 0 headerLen)) raw rawPub p d
            ⟨((toBytes (raw.extract 0 headerLen)).drop 8).take 32, root, stmt, bodyUsed d,
              p.containerBytes⟩ = .ok acc ↔ _
        rw [verifyDecoded_ok_iff]
        constructor
        · rintro ⟨hfl, hfit, hpad, ⟨pubIn, hpub, hbody⟩, rfl⟩
          exact ⟨p, d, pubIn, hhs, hps, rfl, hfl, hfit, hpad, hpub, hbody, rfl, rfl, rfl⟩
        · rintro ⟨p', d', pubIn, hh', hpin', hd', hfl, hfit, hpad, hpub, hbody, e1, e2, e3⟩
          have ep := (checkHeader_ok_iff _ _ _).mpr hh'
          rw [hp] at ep
          cases ep
          cases hd'
          have ek := (checkPins_ok_iff _ _ _ _ _ _).mpr hpin'
          rw [hk] at ek
          cases ek
          refine ⟨hfl, hfit, hpad, ⟨pubIn, hpub, hbody⟩, ?_⟩
          cases acc
          simp only at e1 e2 e3
          subst e1 e2 e3
          rfl

/-- **Completeness of the refinement.** Every input that satisfies the typed predicate is
accepted, with that claim. -/
theorem verifyBytesRel2WithPublic_complete {O : Oracles} {pol : Policy}
    {raw rawDesc rawPub : ByteArray} {acc : Accepted}
    (h : Rel2TypedVerify O pol raw rawDesc rawPub acc) :
    verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok acc :=
  (verifyBytesRel2WithPublic_refines_typed O pol raw rawDesc rawPub acc).mpr h

/-- **Mandatory pins.** An accepted input was verified against a circuit pin and a statement pin
that the caller supplied, no `x_root` pin was given, and the circuit pin is the digest of the
descriptor bytes the verifier decoded. -/
theorem verifyBytesRel2WithPublic_requires_pins {O : Oracles} {pol : Policy}
    {raw rawDesc rawPub : ByteArray} {acc : Accepted}
    (h : verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok acc) :
    pol.xRoot = none ∧ pol.circuit = some acc.circuitRoot ∧
      pol.statement = some acc.stmtDigest ∧ acc.circuitRoot = toBytes (O.hDesc rawDesc) := by
  obtain ⟨_, _, _, _, hpin, _⟩ := (verifyBytesRel2WithPublic_refines_typed _ _ _ _ _ _).mp h
  exact ⟨hpin.1, hpin.2.2.1, hpin.2.2.2.1, hpin.2.1⟩

/-- **No silent downgrade.** Without the explicit opt-in only a `STANDARD` profile is accepted,
and then the descriptor's query count meets the versioned floor. -/
theorem verifyBytesRel2_downgrade_resistant {O : Oracles} {pol : Policy}
    {raw rawDesc rawPub : ByteArray} {acc : Accepted} (hpol : pol.allowReduced = false)
    (h : verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok acc) :
    ∃ p d, checkHeader pol raw = .ok p ∧ decodeCircuitDesc rawDesc = .ok d ∧
      p.securityTier = .standard ∧ standardFloor d ≤ d.queries := by
  obtain ⟨p, d, _, hh, _, hd, hfl, _⟩ := (verifyBytesRel2WithPublic_refines_typed _ _ _ _ _ _).mp h
  have ht : p.securityTier = .standard := by
    obtain ⟨_, _, _, _, _, htier, _⟩ := hh
    cases hs : p.securityTier with
    | standard => rfl
    | reduced =>
      have := htier hs
      rw [hpol] at this
      cases this
  exact ⟨p, d, (checkHeader_ok_iff _ _ _).mpr hh, hd, ht, hfl ht⟩

/-- **The `Q ≥ 128` floor of descriptor version 2**, for the entry point with public inputs:
without the reduced-security opt-in, an accepted proof under a version-2 descriptor has at least
128 queries per opening chain. -/
theorem rel2WithPublic_v2_requires_q128 {O : Oracles} {pol : Policy}
    {raw rawDesc rawPub : ByteArray} {acc : Accepted} {d : CircuitDesc}
    (hpol : pol.allowReduced = false)
    (h : verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok acc)
    (hd : decodeCircuitDesc rawDesc = .ok d) (v : d.version = 2) : 128 ≤ d.queries := by
  obtain ⟨_, d', _, hd', _, hfl⟩ := verifyBytesRel2_downgrade_resistant hpol h
  rw [hd] at hd'
  cases hd'
  simpa [standardFloor, descVersionV2, minStandardQueriesV2, v] using hfl

/-! ### Canonical zero-padded container: no second accepted encoding -/

theorem zeroPadding_drop {raw : ByteArray} {start : Nat}
    (h : zeroPadding raw start = true) :
    (toBytes raw).drop start = List.replicate (raw.size - start) 0 := by
  unfold zeroPadding at h
  rw [List.eq_replicate_iff]
  constructor
  · simp [toBytes]
  · intro b hb
    rw [← Array.all_toList, List.all_eq_true] at h
    have hmem : b ∈ (raw.extract start raw.size).data.toList := by
      rw [ByteArray.data_extract, Array.toList_extract, List.extract_eq_take_drop]
      have hlen : (List.drop start raw.data.toList).length ≤ raw.size - start := by
        simp
      rw [List.take_of_length_le hlen]
      exact hb
    simpa using h b hmem

/-- The only registered relation-2 profile is `fpn2-llm-std-v1`. -/
theorem rel2_profile_eq {p : Fpn2Profile} (hmem : p ∈ profileRegistry)
    (hrel : p.relation = .llmInferenceV2) : p = llmStdV1 := by
  simp only [profileRegistry, List.mem_cons, List.mem_nil_iff, or_false] at hmem
  rcases hmem with rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl | rfl <;>
    first
    | rfl
    | exact absurd hrel (by decide)

/-- An accepted container has exactly the `C_p` bytes of `fpn2-llm-std-v1`. -/
theorem verifyBytesRel2_accepted_size {O : Oracles} {pol : Policy}
    {raw rawDesc rawPub : ByteArray} {acc : Accepted}
    (h : verifyBytesRel2WithPublic O pol raw rawDesc rawPub = .ok acc) :
    raw.size = llmStdV1.containerBytes := by
  obtain ⟨p, _, _, ⟨hdr, _, hl, _, hrel, _, hsz⟩, _⟩ :=
    (verifyBytesRel2WithPublic_refines_typed _ _ _ _ _ _).mp h
  rw [hsz, rel2_profile_eq (lookupProfile_spec hl).1 hrel]

/-- **Uniqueness of the accepted encoding.** Two accepted containers under the same descriptor
that agree on the header and the used body are byte-for-byte equal: an accepted proof has no
second encoding, and changing any padding byte is rejected. -/
theorem verifyBytesRel2_injective_on_accepted {O₁ O₂ : Oracles} {pol₁ pol₂ : Policy}
    {raw₁ raw₂ rawDesc rawPub₁ rawPub₂ : ByteArray} {acc₁ acc₂ : Accepted} {d : CircuitDesc}
    (h₁ : verifyBytesRel2WithPublic O₁ pol₁ raw₁ rawDesc rawPub₁ = .ok acc₁)
    (h₂ : verifyBytesRel2WithPublic O₂ pol₂ raw₂ rawDesc rawPub₂ = .ok acc₂)
    (hd : decodeCircuitDesc rawDesc = .ok d)
    (hused : (toBytes raw₁).take (headerLen + bodyUsed d)
      = (toBytes raw₂).take (headerLen + bodyUsed d)) : raw₁ = raw₂ := by
  have hsize : raw₁.size = raw₂.size :=
    (verifyBytesRel2_accepted_size h₁).trans (verifyBytesRel2_accepted_size h₂).symm
  obtain ⟨_, d₁, _, _, _, hd₁, _, _, hpad₁, _⟩ :=
    (verifyBytesRel2WithPublic_refines_typed _ _ _ _ _ _).mp h₁
  obtain ⟨_, d₂, _, _, _, hd₂, _, _, hpad₂, _⟩ :=
    (verifyBytesRel2WithPublic_refines_typed _ _ _ _ _ _).mp h₂
  rw [hd] at hd₁ hd₂
  cases hd₁
  cases hd₂
  apply toBytes_injective
  rw [← List.take_append_drop (headerLen + bodyUsed d) (toBytes raw₁),
    ← List.take_append_drop (headerLen + bodyUsed d) (toBytes raw₂), hused,
    zeroPadding_drop hpad₁, zeroPadding_drop hpad₂, hsize]

/-! ### The multi-phase challenge schedule -/

theorem squeezeList_length (O : Rel3Oracles) (n : Nat) (t : Fpn2Transcript) :
    (squeezeList O n t).1.length = n := by
  induction n generalizing t with
  | zero => rfl
  | succ n ih => simp [squeezeList, ih]

/-- One challenge list per phase, in descriptor order. -/
theorem phaseSchedule_length (O : Rel3Oracles) (phs : List PhaseDesc) (roots : List Bytes)
    (t : Fpn2Transcript) : (phaseSchedule O phs roots t).1.length = phs.length := by
  induction phs generalizing roots t with
  | nil => rfl
  | cons ph phs ih => simp [phaseSchedule, ih]

/-- Phase `j` receives exactly its declared number of challenges. -/
theorem phaseSchedule_counts (O : Rel3Oracles) (phs : List PhaseDesc) (roots : List Bytes)
    (t : Fpn2Transcript) :
    (phaseSchedule O phs roots t).1.map List.length = phs.map PhaseDesc.nChallenges := by
  induction phs generalizing roots t with
  | nil => rfl
  | cons ph phs ih => simp [phaseSchedule, ih, squeezeList_length]

/-- **Commit-then-challenge ordering.** The challenges of a prefix of the phases depend only on
the group roots of those phases: appending later phases and changing every later root leaves them
unchanged. A phase-`j` challenge is therefore fixed before any root of a later phase enters the
transcript. -/
theorem phaseSchedule_prefix (O : Rel3Oracles) (pre post : List PhaseDesc)
    (roots roots' : List Bytes) (t : Fpn2Transcript)
    (h : roots.take (pre.map PhaseDesc.nGroups).sum = roots'.take (pre.map PhaseDesc.nGroups).sum) :
    (phaseSchedule O (pre ++ post) roots t).1.take pre.length = (phaseSchedule O pre roots' t).1 := by
  induction pre generalizing roots roots' t with
  | nil => simp [phaseSchedule]
  | cons ph pre ih =>
    have h1 : roots.take ph.nGroups = roots'.take ph.nGroups := by
      have := congrArg (List.take ph.nGroups) h
      simpa [List.take_take, Nat.min_eq_left (Nat.le_add_right _ _)] using this
    have h2 : (roots.drop ph.nGroups).take (pre.map PhaseDesc.nGroups).sum
        = (roots'.drop ph.nGroups).take (pre.map PhaseDesc.nGroups).sum := by
      have := congrArg (List.drop ph.nGroups) h
      simpa [List.drop_take] using this
    simp only [List.cons_append, phaseSchedule, List.length_cons, List.take_succ_cons, h1]
    rw [ih _ _ _ h2]

/-! ### `PublicHorner` -/

/-- The AST node `PublicHorner(seq, phase, idx)` evaluates to the Horner value of the public
sequence at the phase challenge. -/
theorem evalAst_publicHorner (r z vs : List Fp3) (ch : List (List Fp3)) (pubIn : PublicInputs)
    (sIdx p cIdx : Nat) :
    evalAst r z vs ch pubIn (.publicHorner sIdx p cIdx)
      = hornerEval (pubIn.seqs[sIdx]?.getD []) (atF (ch[p]?.getD []) cIdx) := rfl

theorem hornerEval_nil (r : Fp3) : hornerEval [] r = zero := rfl

/-- Horner step: appending one token multiplies by the challenge and adds the token. -/
theorem hornerEval_append_singleton (toks : List Nat) (tok : Nat) (r : Fp3) :
    hornerEval (toks ++ [tok]) r = ((hornerEval toks r).mul r).add (fp tok) := by
  simp [hornerEval, List.foldl_append]

#print axioms decodeCircuitDesc_sound_phases
#print axioms decodeCircuitDesc_sound_bounds
#print axioms runs_bind
#print axioms runs_pure
#print axioms runs_read
#print axioms runs_modify
#print axioms runs_liftT
#print axioms runs_need
#print axioms runs_ite
#print axioms runs_bind_read
#print axioms runs_bind_modify
#print axioms runs_bind_absorb
#print axioms runs_bind_absorbAll
#print axioms runs_bind_liftT
#print axioms runs_bind_squeeze
#print axioms runs_bind_squeezeN
#print axioms runs_bind_need
#print axioms runs_bind_fields
#print axioms runs_bind_absorbFields
#print axioms runs_iterM
#print axioms Iter.imp
#print axioms runs_collectM
#print axioms runs_round
#print axioms runs_rounds
#print axioms runs_bind_of
#print axioms runs_bind_round
#print axioms runs_bind_rounds
#print axioms runs_bind_iterM
#print axioms runs_checkSumcheck
#print axioms runs_gkrLayer
#print axioms runs_checkBatch
#print axioms runs_readCoset
#print axioms runs_bind_readCoset
#print axioms runs_chainRound
#print axioms runs_injectCoset
#print axioms runs_foldStep
#print axioms runs_queryCheck
#print axioms runs_openChain
#print axioms runs_bind_openChain
#print axioms runs_groupBatch
#print axioms runs_bind_collectM
#print axioms runs_checkPcs
#print axioms runs_checkBatches
#print axioms runs_checkSumchecks
#print axioms runs_verifyBody
#print axioms verifyBytesRel2WithPublic_pin_before_decode
#print axioms verifyBytesRel2WithPublic_accept_props
#print axioms verifyBytesRel2_pin_before_decode
#print axioms verifyBytesRel2_v2_requires_q128
#print axioms verifyBytesRel2_zero_padding
#print axioms checkHeader_ok_iff
#print axioms checkPins_ok_iff
#print axioms checkPublic_ok_iff
#print axioms runBody_ok_iff
#print axioms finishBody_ok_iff
#print axioms verifyDecoded_ok_iff
#print axioms verifyBytesRel2WithPublic_refines_typed
#print axioms verifyBytesRel2WithPublic_complete
#print axioms verifyBytesRel2WithPublic_requires_pins
#print axioms verifyBytesRel2_downgrade_resistant
#print axioms rel2WithPublic_v2_requires_q128
#print axioms zeroPadding_drop
#print axioms rel2_profile_eq
#print axioms verifyBytesRel2_accepted_size
#print axioms verifyBytesRel2_injective_on_accepted
#print axioms squeezeList_length
#print axioms phaseSchedule_length
#print axioms phaseSchedule_counts
#print axioms phaseSchedule_prefix
#print axioms evalAst_publicHorner
#print axioms hornerEval_nil
#print axioms hornerEval_append_singleton

end Rel2
end FlashProveNext
