#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Build ``lean/STATEMENTS.html``: the main statements in plain words beside their Lean source.

The page is one self-contained file.  Everything about the Lean library is read from
``lean/FlashProveNext/*.lean``, ``lean/check.sh`` and ``lean/THEOREM.md`` at build time.  Only the
plain-English cards (``SECTIONS`` below) are written by hand, and each card names the declaration
it describes.  The build fails if a card names a declaration that no longer exists, so a rename
cannot leave stale words beside different code.

    python3 lean/scripts/build_statements_html.py            # write lean/STATEMENTS.html
    python3 lean/scripts/build_statements_html.py --check    # fail if the page is out of date
    python3 lean/scripts/build_statements_html.py --allow-missing   # draft while renaming

Standard library only.  The Content-Security-Policy hashes are computed from the emitted
``<style>`` and ``<script>`` text and re-verified against the finished page.

The page does not run Lean.  "Axiom audit" on a declaration means that its module ends with
``#print axioms`` for it, and that ``lean/check.sh`` fails on any axiom other than ``propext``,
``Classical.choice`` and ``Quot.sound``.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import html
import json
import re
import sys
from pathlib import Path

LEAN_DIR = Path(__file__).resolve().parents[1]
SRC_DIR = LEAN_DIR / "FlashProveNext"
OUT = LEAN_DIR / "STATEMENTS.html"

DECL_KINDS = ("theorem", "lemma", "def", "abbrev", "structure", "inductive", "class", "instance")
V21_MODULES = ("StratifiedDaily", "FoldGemmSoundness", "L2SketchOrRelBox", "VariantASampling")
DECL_RE = re.compile(
    r"^(?:@\[[^\]]*\]\s*)?(?:(?:private|protected|noncomputable|partial|unsafe)\s+)*"
    r"(" + "|".join(DECL_KINDS) + r")\s+([^\s({\[:]+)")
TOP_RE = re.compile(
    r"^(?:@\[|/-|--|#|(?:private|protected|noncomputable|partial|unsafe)\b|"
    r"(?:" + "|".join(DECL_KINDS) + r")\b|"
    r"(?:namespace|section|end|open|variable|universe|set_option|attribute|mutual|local|example|import|notation|macro|syntax)\b)")


# ============================================================================ hand-written cards
# Each card: declaration as "Module.name", a title, rows of (label, words), and cross-references.
SECTIONS: list[dict] = [
    {
        "id": "algebra",
        "title": "1. Algebraic and sampling primitives",
        "intro": "These are the generic facts that a hash-based proof rests on.  Each is a counting "
                 "statement over a finite field or a finite set of blocks.  None of them mentions a "
                 "particular verifier.",
        "cards": [
            {"decl": "SumcheckSound.sumcheck_sound", "title": "Sumcheck soundness, n variables",
             "rows": [("Given", "A polynomial in n variables with individual degree at most d, a false claim S "
                                "about its sum over the Boolean cube, and any prover whose round polynomial i "
                                "does not depend on challenge i."),
                      ("Then", "The number of challenge vectors on which every round check and the final "
                               "evaluation pass is at most n·d / |F| of all challenge vectors."),
                      ("Does not say", "That any shipped verifier is this protocol, or that its challenges are "
                                       "uniform.  Those are separate obligations.")],
             "paper": "§6.1", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "LogUp.logup_sound_prob", "title": "LogUp lookup soundness",
             "rows": [("Given", "A table with distinct entries, a list of values that is not a valid lookup into "
                                "that table, and a field whose characteristic exceeds the list length."),
                      ("Then", "For a uniform challenge, the chance of avoiding every pole while still satisfying "
                               "the harmonic identity is at most (values + table size) / |F|.")],
             "paper": "§6.1", "specs": [("Spec 05", "05-computation-model.md")]},
            {"decl": "SpotCheck.frac_bad_bound", "title": "Spot-check miss bound",
             "rows": [("Given", "A pool of blocks in which at least a fraction num/den is bad, and k draws taken "
                                "uniformly with replacement."),
                      ("Then", "At most a (1 − num/den)^k fraction of draw sequences miss every bad block."),
                      ("Does not say", "How large the bad fraction is for a given cheat.  With the draw counts of "
                                       "the current welded circuit, a cheat confined to few units has a large "
                                       "miss probability.")],
             "paper": "§6.2", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Soundness.fp3Field_card", "title": "The challenge field is a field of size p³",
             "rows": [("Then", "With p the Goldilocks prime (proved prime here), X³ − 2 is irreducible and the "
                               "extension used for challenges has exactly p³ elements.  The executable "
                               "arithmetic is proved to be the arithmetic of this field.")],
             "paper": "§6.1", "specs": [("Spec 11", "11-wire-format.md")]},
        ],
    },
    {
        "id": "zk",
        "title": "2. Masking",
        "intro": "Zero knowledge is argued by showing that masked messages are distributed independently "
                 "of the secret.  These theorems cover linear and causal masking of one transcript.",
        "cards": [
            {"decl": "MaskJoint.multiround_independent_causal", "title": "Causal multi-round masking",
             "rows": [("Given", "Rounds whose messages are a surjective group homomorphism of fresh randomness "
                                "plus a shift that depends on the witness and on earlier messages only."),
                      ("Then", "For any two witnesses, every transcript is produced by the same number of random "
                               "strings, so the transcript distribution does not depend on the witness."),
                      ("Does not say", "That a deployed transcript has this form.  Mapping the prover's messages "
                                       "to this shape is done on paper.")],
             "paper": "§7", "specs": [("Spec 03", "03-zero-knowledge.md")]},
            {"decl": "MaskJoint.libra_mask_bijective", "title": "Libra outer mask is a bijection",
             "rows": [("Given", "A field with 2 ≠ 0 and a nonzero mask challenge."),
                      ("Then", "The map from mask coefficients to the masking part of the sumcheck transcript is a "
                               "bijection.")],
             "paper": "§7", "specs": [("Spec 03", "03-zero-knowledge.md")]},
            {"decl": "Fpn2EndToEnd.rel4_joint_view_independent", "title": "Linear view of relation 4",
             "rows": [("Given", "The joint mask of relation 4, with the stated nonzero challenges and with blinding "
                                "rows whose weights span the extension field over the base field."),
                      ("Then", "The number of masks that produce a given linear view is the same for any two "
                               "witnesses."),
                      ("Does not say", "Anything about non-linear messages, Merkle openings, random-oracle "
                                       "programming, several proofs, or relation 2.")],
             "paper": "§7", "specs": [("Spec 03", "03-zero-knowledge.md"), ("Spec 11", "11-wire-format.md")]},
        ],
    },
    {
        "id": "bytes",
        "title": "3. Executable byte verifiers",
        "intro": "These modules use Lean core only.  They define verifiers that run on raw bytes, and prove "
                 "what acceptance of those bytes implies about the parsed object.  They are compared with the "
                 "Rust and Python verifiers on golden vectors; that comparison is a test, not a proof.",
        "cards": [
            {"decl": "Fpn2Wire.parseContainer_injective_on_accepted", "title": "One encoding per proof",
             "rows": [("Given", "Two byte strings that the strict FPN2 parser accepts as the same container."),
                      ("Then", "The two byte strings are equal.")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "VerifyBytes.verifyBytes_refines_typed", "title": "Relation 1: bytes imply the typed checks",
             "rows": [("Given", "The byte verifier accepts."),
                      ("Then", "The input is the canonical zero-padded container of a registered profile, the "
                               "security-tier policy holds, and every typed check holds."),
                      ("Does not say", "That relation 1 proves a useful statement.  It is a verification harness.")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel3.verifyBytesRel3_refines_typed", "title": "Relation 3: bytes imply the typed checks",
             "rows": [("Given", "The relation-3 byte verifier accepts."),
                      ("Then", "The input is canonical for its registered profile and the GKR, polynomial "
                               "commitment and query checks all hold, relative to abstract hash functions."),
                      ("Does not say", "That the hash is a random oracle, or that the checks are sound for the "
                                       "statement.")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Soundness.verifyBytesRel4_accept_field", "title": "Relation 4: acceptance as field equations",
             "rows": [("Given", "The relation-4 byte verifier accepts."),
                      ("Then", "The parsed container carries the pinned circuit root, and the layer, zerocheck, "
                               "folding and query equations hold as equations in the field of size p³."),
                      ("Does not say", "That an accepted false statement is unlikely.  No theorem here has that "
                                       "form without further assumptions (section 5).")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
        ],
    },
    {
        "id": "rel2",
        "title": "4. Relation 2: the verifier of the LLM circuit",
        "intro": "The welded Transformer circuit is verified as relation 2 (descriptor version 2) of the "
                 "FPN2 format. Lean interprets the same decoded polynomial ASTs, signed lookup blocks, "
                 "public inputs and phase challenges as the verifier. The lifetime theorem for that "
                 "descriptor remains conditional on the full wire-round analysis and extraction.",
        "cards": [
            {"decl": "Fpn2Rel2.verifyBytesRel2WithPublic_refines_typed", "title": "Relation 2: bytes iff typed checks",
             "rows": [("Given", "A container, descriptor, public-input blob and pinned circuit and statement digests."),
                      ("Then", "The executable byte verifier accepts if and only if the versioned header, mandatory "
                               "pins, Q >= 128 version-2 floor, canonical zero padding and typed multi-phase GKR, "
                               "sumcheck, Libra and PCS query equations all hold."),
                      ("Does not say", "That the hash oracles are random oracles; conditional soundness is in section 5.")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2.verifyBytesRel2_pin_before_decode", "title": "Pins are checked before decoding",
             "rows": [("Given", "A container with a valid header whose circuit or statement pin check fails."),
                      ("Then", "The verifier returns that pin error.  The descriptor is not decoded first.")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2.verifyBytesRel2_v2_requires_q128", "title": "At least 128 queries",
             "rows": [("Given", "Acceptance under a standard-tier profile with a version-2 descriptor."),
                      ("Then", "The descriptor asks for at least 128 queries, the unique-decoding floor.")],
             "paper": "§6.3", "specs": [("Spec 02", "02-soundness.md"), ("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2Soundness.rel2_query_miss_le", "title": "Unique-decoding query bound at Q >= 128",
             "rows": [("Given", "At least 128 independent query positions against the rate-1/8 unique-decoding radius 7/16."),
                      ("Then", "The per-round proximity miss factor (9/16)^Q is at most 2^-106 (whereas Q = 72 is "
                               "proved insufficient for 2^-106).")],
             "paper": "§6.3", "specs": [("Spec 02", "02-soundness.md"), ("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2Semantics.ir_correspondence", "title": "Initial claims imply the decoded circuit",
             "rows": [("Given", "The initial unbatched AST marginals and vanishing lookup numerators at "
                                "injective fingerprints over the encoded tuples."),
                      ("Then", "Every decoded AST marginal and signed lookup balance holds over the placed "
                               "witness cells. The checked descriptor retains equations and tuple IDs."),
                      ("Scope", "The Python generator and the correspondence between the encoded slots and "
                                "the full trace pools remain separate obligations.")],
             "paper": "§6.3", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2Soundness.rel2_round_false_to_true", "title": "One wire sumcheck round",
             "rows": [("Given", "A typed wire round of degree d and a different starting value from that of "
                                "the honest degree-at-most-d partial sum."),
                      ("Then", "A true next claim requires the challenge to be one of at most d roots in "
                               "the field of size p³.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Semantics.rs_group_unique", "title": "Unique decoding on the native subgroup",
             "rows": [("Given", "Two rate-1/8 Reed–Solomon polynomials within distance 7/16 of one "
                                "word on the verifier's initial subgroup."),
                      ("Then", "The polynomials are equal. Existence through all fold layers is a remaining premise.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Semantics.merkle_opening_collision", "title": "Merkle opening conflicts",
             "rows": [("Given", "Two different cosets verified at one index and depth under a common root."),
                      ("Then", "Two distinct hash inputs actually computed by these paths have the same hash.")],
             "paper": "§6.4", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2Analysis.foldStep_codeword", "title": "Native relation-2 codeword fold",
             "rows": [("Given", "A typed fold step with a combined coset on a polynomial of degree below 4m."),
                      ("Then", "Its output equals the evaluation of the folded polynomial at the next subgroup point."),
                      ("Remaining work", "Obtain the current polynomial from authenticated words and proximity.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Analysis.weighted_fold_agreement", "title": "Weighted agreement with a fixed candidate",
             "rows": [("Given", "N fixed coefficient differences and nonnegative path weights."),
                      ("Then", "At most 2N/p³ of fold challenge pairs increase agreement by cancellation."),
                      ("Remaining work", "Establish the corresponding statement for candidates obtained during the adaptive protocol.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Analysis.lookup_gamma_beta_escape", "title": "Ordered relation-2 lookup challenges",
             "rows": [("Given", "Fixed invalid lookup rows with T keys, width at most w and injective tuple polynomials."),
                      ("Then", "The collision, pole and harmonic-zero pairs occupy at most (wT² + 2T)/p³ of uniform pairs.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Analysis.challenge_raw_escape_card_le", "title": "Algebraic challenge limb reduction",
             "rows": [("Given", "A uniform 48-byte squeeze interpreted as three 128-bit limbs, reduced modulo p."),
                      ("Then", "Each canonical triple has probability at most (1/p + 2^-128)^3.")],
             "paper": "§6.4", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2Analysis.hash_grade_40_bad_accept_card_le", "title": "Production-profile sampling count",
             "rows": [("Given", "A fixed trace, 42 independent uniform draws per pool and rejection on every bad draw."),
                      ("Then", "All checks pass while any pool is at least half bad with probability at most 2^-42."),
                      ("Remaining work", "Derive the distribution and local checks from the committed full trace and circuit slots.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Composition.opening_binds_of_logged_decoding", "title": "Reconstruct the group word",
             "rows": [("Given", "A complete reverse traversal of recorded Merkle frames at each root and "
                                "canonical cells encoding a word within distance 7/16 of the reconstructed word."),
                      ("Then", "The reconstructed words and cells satisfy the decoded circuit's opening predicate."),
                      ("Remaining work", "Show coverage of the needed frames and existence of the nearby codewords.")],
             "paper": "§6.4", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2Rel2Composition.Rel2.RoundsSpec.escape_of_false_start", "title": "A full list of wire rounds",
             "rows": [("Given", "The verifier's typed round list and a bounded-degree honest partial-sum model, "
                                "with a false first sum and a matching terminal value."),
                      ("Then", "An actual squeezed challenge is a root of a nonzero discrepancy polynomial "
                               "whose degree is at most the wire degree.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Composition.prefix_fold_agreement_card_le", "title": "Fold agreement with prefix-dependent candidates",
             "rows": [("Given", "A candidate with at most L cosets determined before each of N fresh uniform "
                                "challenge pairs. Path weights can depend on subsequent answers."),
                      ("Then", "The probability of any pair improving weighted agreement by cancellation is "
                               "at most 2NL/p³.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2Rel2Composition.Rel2.ChainSpec.final_const_of_exact_layers", "title": "The actual weighted terminal equation",
             "rows": [("Given", "An accepted chain with at least one query and exact codeword layers satisfying "
                                "the stated dimensions and degree bounds."),
                      ("Then", "The constant of the injected recurrence satisfies the chain's terminal equation.")],
             "paper": "§6.4", "specs": [("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2EndToEnd.fpn2_rel2_v2_welded_inference_soundness", "title": "Conditional Relation-2 v2 soundness",
             "rows": [("Given", "A version-2 game satisfying Rel2CryptoAssumptions with at most 2^64 "
                                "oracle answers and total failure mass at most 2^-42."),
                      ("Then", "Bad acceptance has probability at most 2^-40. Outside this event, accepted "
                               "proofs have a root-bound opening satisfying the decoded descriptor under "
                               "the proof's public inputs and phase challenges."),
                      ("Remaining premises", "Fiat–Shamir challenge assignment, log coverage, decoding existence, event masses, "
                                              "terminal proximity and the complete round-by-round reduction.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md"), ("Spec 11", "11-wire-format.md")]},
            {"decl": "Fpn2EndToEnd.fpn2_rel2_v2_hash_grade_40_soundness", "title": "Accepted bytes and the half-bad threshold",
             "rows": [("Given", "A fixed precommitted trace with 42 independent uniform complete draws per pool, "
                                "a proof-only Relation-2 game for each draw vector, and the slot-to-trace premise."),
                      ("Then", "Outside a combined event with mass at most 2^-40, every acceptance has a satisfying "
                               "decoded witness and fewer than half the blocks in each pool are bad."),
                      ("Remaining work", "Derive the joint draw law and slot-to-trace premise from production.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md")]},
            {"decl": "Fpn2EndToEnd.rel2_v2_zk_simulator_indistinguishable", "title": "Causal multi-round simulator model",
             "rows": [("Given", "A protocol instance of Rel2ZkProtocol whose non-degenerate blinding rows have "
                                "surjective upper-block Reed-Solomon evaluations."),
                      ("Then", "At every non-degenerate transcript the honest prover and the public simulator assign "
                               "equal probability, with total l1 distance bounded by twice the degenerate mass."),
                      ("Does not say", "That Merkle roots are simulated without random-oracle programming, or that "
                                       "the shipped Python prover is mechanically proved to instantiate Rel2ZkProtocol.")],
             "paper": "§7", "specs": [("Spec 03", "03-zero-knowledge.md")]},
        ],
    },
    {
        "id": "lifetime",
        "title": "5. Lifetime bounds, and what they assume",
        "intro": "These bounds count over many adaptive random-oracle queries.  Every one of them is "
                 "conditional.  Read the assumptions before the bound.",
        "cards": [
            {"decl": "Fpn2EndToEnd.CryptoAssumptions", "title": "The assumption record",
             "rows": [("Contains", "Twelve fields: the prepared round before each query, lazy sampling, a failure "
                                   "event and its mass, an extractor and its binding, a correspondence between the "
                                   "compiled constraint system and the verifier's equations, proximity of the "
                                   "polynomial commitment, and a round-by-round analysis of the protocol."),
                      ("Weight", "The last field is the unformalized soundness analysis of the protocol itself.  The "
                                 "record can be inhabited with failure mass 1, so its content is entirely in how "
                                 "small that mass is.  Lean does not establish a small value.")],
             "paper": "§6.4", "specs": [("Spec 07", "07-assumptions-and-lean.md")]},
            {"decl": "Fpn2EndToEnd.rel4_e2e_lifetime_k105", "title": "Relation 4, conditional lifetime bound",
             "rows": [("Given", "A relation-4 game, an assumption record with failure mass at most 2⁻⁴², 105 draws, "
                                "bad density one half, and at most 2⁶⁴ oracle queries."),
                      ("Then", "The executable verifier accepts a claim with no committed satisfying witness with "
                               "probability at most 2⁻⁴⁰."),
                      ("Does not say", "Anything unconditional, and nothing about relation 2 or the draw counts of "
                                       "the welded LLM circuit.")],
             "paper": "§6.4", "specs": [("Spec 02", "02-soundness.md"), ("Spec 07", "07-assumptions-and-lean.md")]},
            {"decl": "ProtocolBridge.fpn_protocol_lifetime_soundness", "title": "Protocol-level composition",
             "rows": [("Given", "A protocol that satisfies the round-by-round specification, per-round escape bounds, "
                                "a miss bound of at most 2⁻¹⁰⁵ and a failure event of mass at most 2⁻⁴²."),
                      ("Then", "Over at most 2⁶⁴ adaptive queries, the bad-accept probability is at most 2⁻⁴⁰."),
                      ("Does not say", "That any program satisfies the specification.")],
             "paper": "§6.4", "specs": [("Spec 01", "01-relation.md"), ("Spec 02", "02-soundness.md")]},
        ],
    },
    {
        "id": "decode",
        "title": "6. Sampling and constrained decoding",
        "intro": "These theorems describe protocol components in the specifications.  The current welded LLM "
                 "circuit does not check how a reply token was sampled, and it enforces JSON Schema with its "
                 "own byte automaton gadgets, which these theorems are not linked to.",
        "cards": [
            {"decl": "BucketSampling.bucket_sampling_complete", "title": "Bucketed keyed sampling is complete",
             "rows": [("Then", "A sampler that follows the bucketed integer construction passes all of the relaxed "
                               "checks of that construction."),
                      ("Does not say", "That the welded circuit runs these checks.  It does not.")],
             "paper": "§9", "specs": [("Spec 06", "06-tolerance-and-cheats.md")]},
            {"decl": "ConstrainedMask.constrained_mask_check_sound", "title": "Binding a decoding mask",
             "rows": [("Given", "A one-hot automaton state and a committed mask row that differs from the row that "
                                "state selects."),
                      ("Then", "The multilinear check passes on at most v_b / |E| of the evaluation points.")],
             "paper": "§9", "specs": [("Spec 05", "05-computation-model.md"), ("Spec 01", "01-relation.md")]},
        ],
    },
    {
        "id": "v21",
        "title": "7. v2.1 design: daily sampling, folded GEMM, tolerance box, sampling layer",
        "intro": "These theorems are the algebra and the counting behind the v2.1 design.  The circuits they "
                 "describe are not connected to an executable Lean verifier, and every measured quantity is a "
                 "hypothesis.  THEOREM.md section 2.6 lists the premises each one leaves open.",
        "cards": [
            {"decl": "StratifiedDaily.daily_tier_soundness", "title": "Daily tier: round-by-round bound",
             "rows": [("Given", "A lazy-sampled game in which every bad acceptance is an extraction or binding "
                                "failure (density at most Δ), a sampling miss (density at most δ), or enters the "
                                "escape set of a doomed state at some query (at most ε̄ per query)."),
                      ("Then", "The bad-accept density is at most Δ + δ + Q·ε̄."),
                      ("Does not say", "That a sampled bad unit dooms the proof.  That is the hypothesis hpath; it "
                                       "needs an analysis of the v2.1 circuits that does not exist yet.")]},
            {"decl": "StratifiedDaily.stratified_miss_le", "title": "Daily tier: sampling miss per tensor",
             "rows": [("Given", "One stratum per weight tensor, k_s draws in stratum s mapped from a seed in "
                                "[0, 2^h), and some non-empty stratum whose good units are at most a (1 − β_s) "
                                "fraction."),
                      ("Then", "At most a (1 − β_s)^k_s + k_s·C_s / 2^h fraction of the seeds send every draw to a "
                               "good unit."),
                      ("Does not say", "How large β_s is for a given cheat.  Bad-unit fractions are measurements.")]},
            {"decl": "StratifiedDaily.token_local_miss_ge", "title": "The daily tier is not a full check",
             "rows": [("Given", "Per-draw bad probability mass φ ∈ [0, 1] and k independent draws."),
                      ("Then", "All k draws miss with probability (1 − φ)^k ≥ 1 − k·φ."),
                      ("Does not say", "That unit-count fraction equals φ under the finite seed map ⌊x·C/2^h⌋ when "
                                       "C ∤ 2^h; fiber sizes can differ by 1, adding a small bias.")]},
            {"decl": "FoldGemmSoundness.fold_power_zero_card_le", "title": "Folded GEMM: two-challenge fold",
             "rows": [("Given", "A nonzero n × T difference matrix D over a finite field F."),
                      ("Then", "At most ((n − 1) + (T − 1))·|F| of the |F|² challenge pairs (α, β) satisfy "
                               "Σ α^i β^j D_ij = 0."),
                      ("Does not say", "That the fold_gemm circuit reduces to this identity.  That reduction is a "
                                       "premise.")]},
            {"decl": "FoldGemmSoundness.wraparound_witness_exists", "title": "Single-row linear map is surjective over F_p",
             "rows": [("Given", "A nonzero weight row w over the prime field and any target value."),
                      ("Then", "Some field vector x has inner product ⟨w, x⟩ equal to the target."),
                      ("Does not say", "That deleting the input range check breaks a multi-row circuit by itself; "
                                       "circuit-level forgery without range checks is demonstrated empirically.")]},
            {"decl": "L2SketchOrRelBox.relbox_gemm_cell_sound", "title": "One GEMM cell inside its box",
             "rows": [("Given", "Non-negative integer limbs and a sign bit satisfying the integer box decoding "
                                "equations for (Y, E) with slope S and constant c, range-checked inputs, and "
                                "Y − E ≡ Σ w_k x_k (mod p)."),
                      ("Then", "S·|Y − Σ w_k x_k| ≤ |Y| + S·(c + 2) over the integers."),
                      ("Does not say", "That finite-width limbs fit an instance, that field gates lift to the "
                                       "integer decoding equations, or that honest kernels stay inside the box.")]},
            {"decl": "L2SketchOrRelBox.twoHot_single_dist", "title": "One sketch row on two equal coordinates",
             "rows": [("Given", "w = (1, 1, 0, …, 0) in any dimension at least 2 and one uniform row with entries "
                                "0 (probability 1/2) and ±1 (probability 1/4 each)."),
                      ("Then", "The ratio ⟨π, w⟩² / ‖w‖² is 0 with probability 3/8, 1/2 with probability 1/2 and 2 "
                               "with probability 1/8.  For a 1-hot vector it is 0 or 1 with probability 1/2 each.")]},
            {"decl": "L2SketchOrRelBox.oneHot_bound_not_universal", "title": "The 1-hot constant is not a general bound",
             "rows": [("Given", "A sketch with 256 rows and the constant c_lo = 73, for which a 1-hot vector has "
                                "lower-tail probability at most 2^-40 (oneHot_lower_tail_le)."),
                      ("Then", "In every dimension n ≥ 2 some nonzero integer vector has "
                               "Pr[‖Θw‖² < 73·‖w‖²] > 2^-40.  For w = (1, 1, 0, …, 0) the probability exceeds 2^-34 "
                               "(twoHot_lower_tail_gt).  The same holds at 1024 rows and c_lo = 306: at most 2^-128 "
                               "against more than 2^-106."),
                      ("Does not say", "What the worst-case vector is, or anything about the modular statement "
                                       "with constant 30 in the literature.")]},
            {"decl": "L2SketchOrRelBox.kronecker_count", "title": "Exact tail counts by digit extraction",
             "rows": [("Given", "A finite alphabet A with a value X(a) per symbol, τ rows, a threshold s and a base "
                                "b > |A|^τ + 1."),
                      ("Then", "The number of row sequences with Σ X(x_t) < s equals "
                               "((Σ_a b^X(a))^τ mod b^s) mod (b − 1).")]},
            {"decl": "VariantASampling.argmax_of_selected_row", "title": "Exact argmax on canonical logits",
             "rows": [("Given", "The selected value equals the logit of token u, and the selected value minus "
                                "every logit is non-negative."),
                      ("Then", "Token u is a maximiser."),
                      ("Does not say", "That the served engine emits the canonical choice.  That affects "
                                       "completeness only.")]},
            {"decl": "VariantASampling.exact_bucket_sample_unique", "title": "Unique accepted pair given fixed (X, score, u48)",
             "rows": [("Given", "Fixed equal-weight bucket table X, bucket scores pairwise distinct on positive-mass "
                                "buckets, a threshold u48, and two pairs (bucket, index) passing ExactChecks."),
                      ("Then", "The two pairs are equal.  exact_bucket_sample_exists shows that if a positive-mass "
                               "bucket exists, the best-scoring bucket passes for some index."),
                      ("Does not say", "That (X, score, u48) are deterministically mapped and circuit-bound from "
                                       "(logits, key, ctx, position), or that the PRF key is pseudorandom.")]},
        ],
    },
]

# Modules that existed when the cards above were written.  Others are listed in a notice.
CARD_AUTHOR_MODULES = frozenset(
    "SpotCheck StdAlg Mask Sumcheck StdAlgOps MaskJoint SumcheckSound Grinding LogUp Gadgets BoundedLift "
    "Speculative LinearAttn ArchGeneral LifetimeSoundness RoundByRound BucketSampling ProtocolBridge "
    "ConstrainedMask Fpn2Wire Fpn2Transcript VerifyBytes Fpn2Rel3 Fpn2Rel2 Fpn2Rel2Soundness Fpn2Rel2Semantics Fpn2Rel4 Fpn2Rel5 "
    "Fpn2Soundness Fpn2Gadgets Fpn2Rel2Analysis Fpn2Rel2Composition Fpn2EndToEnd "
    "StratifiedDaily FoldGemmSoundness L2SketchOrRelBox VariantASampling".split())


# ============================================================================ Lean source parsing
def strip_comments(lines: list[str]) -> list[str]:
    """Return the lines with comments and string contents blanked, keeping line structure."""
    out, depth = [], 0
    for line in lines:
        buf, i, in_str = [], 0, False
        while i < len(line):
            two = line[i:i + 2]
            if depth:
                if two == "/-":
                    depth, i = depth + 1, i + 2
                elif two == "-/":
                    depth, i = depth - 1, i + 2
                else:
                    i += 1
            elif in_str:
                if line[i] == "\\":
                    i += 2
                    continue
                in_str = line[i] != '"'
                i += 1
            elif two == "/-":
                depth, i = 1, i + 2
            elif two == "--":
                break
            else:
                in_str = line[i] == '"'
                buf.append(line[i])
                i += 1
        out.append("".join(buf))
    return out


def statement_end(code: list[str], start: int, end: int, kind: str) -> int:
    """Last line (0-based) of a theorem's statement: where the proof is introduced."""
    if kind not in ("theorem", "lemma"):
        return end
    depth = 0
    for j in range(start, end + 1):
        line = code[j]
        if j > start and depth == 0 and re.match(r"^\s*\|", line):
            return j - 1
        i = 0
        while i < len(line):
            c = line[i]
            if c in "([{⟨":
                depth += 1
            elif c in ")]}⟩":
                depth -= 1
            elif depth == 0 and line[i:i + 2] == ":=" and not re.search(r"\b(?:let|have|letI|haveI)\b", line[:i]):
                return j
            i += 1
    return end


def docstring_start(lines: list[str], decl_line: int) -> int:
    """If a ``/-- ... -/`` block ends directly above, return its first line, else ``decl_line``."""
    j = decl_line - 1
    while j >= 0 and lines[j].startswith("@["):
        j -= 1
    if j >= 0 and lines[j].rstrip().endswith("-/"):
        k = j
        while k >= 0 and "/-" not in lines[k]:
            k -= 1
        if k >= 0 and lines[k].lstrip().startswith("/--"):
            return k
    return decl_line


def parse_module(path: Path) -> dict:
    text = path.read_text(encoding="utf-8")
    lines = text.split("\n")
    code = strip_comments(lines)
    stack: list[tuple[str, str]] = []
    decls: list[dict] = []
    audited: list[str] = []
    for i, line in enumerate(code):
        if m := re.match(r"^(namespace|section)(?:\s+([\w.']+))?\s*$", line):
            stack.append((m.group(1), m.group(2) or ""))
        elif m := re.match(r"^end(?:\s+([\w.']+))?\s*$", line):
            if stack:
                stack.pop()
        elif m := re.match(r"^#print axioms\s+(\S+)", line):
            audited.append(m.group(1))
        elif m := DECL_RE.match(line):
            kind, name = m.group(1), m.group(2)
            if kind == "instance" and (name.startswith(":") or not re.match(r"[\w«]", name)):
                continue
            ns = [n for k, n in stack if k == "namespace" and n]
            full = ".".join(ns + [name]).removeprefix("FlashProveNext.")
            decls.append({"name": full, "kind": kind, "line": i, "ns": ns})
    for d in decls:
        j = d["line"] + 1
        while j < len(lines):
            # A top-level command, or a comment block, in column 0 closes the declaration.
            if lines[j] and not lines[j][0].isspace() and TOP_RE.match(lines[j]):
                break
            j += 1
        end = j - 1
        while end > d["line"] and not lines[end].strip():
            end -= 1
        d["end"] = end
        d["stmt_end"] = statement_end(code, d["line"], end, d["kind"])
        d["doc"] = docstring_start(lines, d["line"])
    header = ""
    if m := re.match(r"\s*/-!?(.*?)-/", text, re.S):
        header = m.group(1).strip()
    return {
        "name": path.stem, "lines": lines, "decls": decls, "audited": audited, "header": header,
        "sha": hashlib.sha256(text.encode()).hexdigest()[:12],
    }


def load_library() -> dict[str, dict]:
    mods = {p.stem: parse_module(p) for p in sorted(SRC_DIR.glob("*.lean"))}
    unresolved: list[str] = []
    for mod in mods.values():
        flagged = set()
        for ref in mod["audited"]:
            short = ref.removeprefix("FlashProveNext.")
            hits = [d for d in mod["decls"] if d["name"] == short] or \
                   [d for d in mod["decls"] if d["name"].endswith("." + short) or short.endswith("." + d["name"])]
            if not hits:
                unresolved.append(f"{mod['name']}: {ref}")
            for d in hits:
                flagged.add(d["name"])
        for d in mod["decls"]:
            d["audited"] = d["name"] in flagged
    # Audited names that are not top-level declarations (structure projections and the like).
    for mod in mods.values():
        mod["unresolved_audits"] = [u for u in unresolved if u.startswith(mod["name"] + ":")]
    return mods


def resolve(mods: dict[str, dict], ref: str) -> tuple[str, dict] | None:
    mod, _, name = ref.partition(".")
    if mod not in mods:
        return None
    exact = [d for d in mods[mod]["decls"] if d["name"] == name]
    hits = exact or [d for d in mods[mod]["decls"] if d["name"].split(".")[-1] == name]
    return (mod, hits[0]) if len(hits) >= 1 else None


# ============================================================================ THEOREM.md
_TEX = {
    r"\mathbb F": "𝔽", r"\mathbb{F}": "𝔽", r"\mathbb E": "𝔼", r"\mathbb{E}": "𝔼", r"\mathbb Z": "ℤ",
    r"\mathbb{Z}": "ℤ", r"\mathbb R": "ℝ", r"\le": "≤", r"\leq": "≤", r"\ge": "≥", r"\geq": "≥",
    r"\ne": "≠", r"\neq": "≠", r"\in": "∈", r"\notin": "∉", r"\cdot": "·", r"\to": "→", r"\mapsto": "↦",
    r"\approx": "≈", r"\equiv": "≡", r"\times": "×", r"\sum": "∑", r"\prod": "∏", r"\forall": "∀",
    r"\exists": "∃", r"\sigma": "σ", r"\rho": "ρ", r"\varepsilon": "ε", r"\epsilon": "ε",
    r"\Delta": "Δ", r"\delta": "δ", r"\beta": "β", r"\lambda": "λ", r"\alpha": "α", r"\gamma": "γ",
    r"\theta": "θ", r"\iota": "ι", r"\omega": "ω", r"\mu": "μ", r"\tau": "τ", r"\Pi": "Π",
    r"\subseteq": "⊆", r"\setminus": "∖", r"\lceil": "⌈", r"\rceil": "⌉", r"\lfloor": "⌊",
    r"\rfloor": "⌋", r"\ll": "≪", r"\gg": "≫", r"\pm": "±", r"\dots": "…", r"\ldots": "…",
    r"\wedge": "∧", r"\vee": "∨", r"\neg": "¬", r"\Longrightarrow": "⟹", r"\implies": "⟹",
    r"\iff": "⟺", r"\Vert": "‖", r"\circ": "∘", r"\star": "⋆", r"\ast": "∗", r"\pmod": "mod ",
    r"\Pr": "Pr", r"\ln": "ln", r"\log": "log", r"\max": "max", r"\min": "min", r"\bar": "",
    r"\left": "", r"\right": "", r"\,": " ", r"\;": " ", r"\!": "", r"\ ": " ", r"\quad": "  ",
    r"\rm": "", r"\ell": "ℓ", r"\pi": "π", r"\{": "{", r"\}": "}", r"\_": "_", r"\|": "‖",
}


def tex_to_text(s: str) -> str:
    """Readable Unicode for the small subset of TeX that THEOREM.md uses (HTML-escaped)."""
    s = re.sub(r"\\(?:mathsf|mathrm|text|textit|mathbf|operatorname|mathcal|mathit)\{([^{}]*)\}", r"\1", s)
    s = re.sub(r"\\(?:tilde)\s*\{?([A-Za-z])\}?", "\\1\u0303", s)
    s = re.sub(r"\\(?:hat)\s*\{?([A-Za-z])\}?", "\\1\u0302", s)
    s = re.sub(r"\\sqrt\s*\{([^{}]*)\}", r"√(\1)", s)
    s = re.sub(r"\\sqrt\s*([A-Za-z0-9])", r"√\1", s)
    for _ in range(3):
        s = re.sub(r"\\[td]?frac\{([^{}]*)\}\{([^{}]*)\}", r"(\1)/(\2)", s)
    for key in sorted(_TEX, key=len, reverse=True):
        tail = r"(?![A-Za-z])" if key[-1].isalpha() and not key.startswith(r"\mathbb ") else ""
        s = re.sub(re.escape(key) + tail, lambda _m, k=key: _TEX[k], s)
    s = re.sub(r"\\mathcal\s+", "", s)
    out = html.escape(s, quote=False)
    for mark, tag in (("^", "sup"), ("_", "sub")):
        out = re.sub(re.escape(mark) + r"\{((?:[^{}]|\{[^{}]*\})*)\}", rf"<{tag}>\1</{tag}>", out)
        out = re.sub(re.escape(mark) + r"([A-Za-z0-9⋆∗])", rf"<{tag}>\1</{tag}>", out)
    return out


def md_inline(s: str) -> str:
    tokens = re.split(r"(`[^`]*`|\$[^$]*\$)", s)
    out = []
    for tok in tokens:
        if len(tok) >= 2 and tok[0] == "`" and tok[-1] == "`":
            out.append(f"<code>{html.escape(tok[1:-1], quote=False)}</code>")
        elif len(tok) >= 2 and tok[0] == "$" and tok[-1] == "$":
            out.append(f'<span class="math">{tex_to_text(tok[1:-1])}</span>')
        else:
            t = html.escape(tok, quote=False)
            out.append(t)
    joined = "".join(out)
    joined = re.sub(r"\*\*(.+?)\*\*", r"<b>\1</b>", joined)
    joined = re.sub(r"\[([^\[\]]+)\]\(([^()\s]+)\)",
                    lambda m: f'<a href="{html.escape(m.group(2))}">{m.group(1)}</a>', joined)
    return joined


def split_row(line: str) -> list[str]:
    cells, buf, code, math_ = [], [], False, False
    body = line.strip()[1:]
    if body.endswith("|"):
        body = body[:-1]
    i = 0
    while i < len(body):
        c = body[i]
        if c == "\\" and i + 1 < len(body):
            buf.append(body[i:i + 2])
            i += 2
            continue
        if c == "`":
            code = not code
        elif c == "$" and not code:
            math_ = not math_
        if c == "|" and not code and not math_:
            cells.append("".join(buf).strip())
            buf = []
        else:
            buf.append(c)
        i += 1
    cells.append("".join(buf).strip())
    return cells


def parse_theorem_md() -> dict:
    text = (LEAN_DIR / "THEOREM.md").read_text(encoding="utf-8")
    m = re.search(r"Theorem Inventory \((\d+) Modules, (\d+) Axiom-Checked Declarations\)", text)
    stated = (int(m.group(1)), int(m.group(2))) if m else None
    tables, heading, rows, header = [], "", [], None
    for line in text.split("\n") + [""]:
        if line.startswith("#"):
            heading = line.lstrip("# ").strip()
        if line.startswith("|"):
            cells = split_row(line)
            if header is None:
                header = cells
            elif not all(re.fullmatch(r":?-+:?", c or "-") for c in cells):
                rows.append(cells)
        elif header is not None:
            if rows and len(header) >= 3:
                tables.append({"heading": heading, "header": header, "rows": rows})
            rows, header = [], None
    return {"stated": stated, "tables": tables}


# ============================================================================ page assembly
CSS = """
:root{--serif:Georgia,"Times New Roman",serif;--mono:"SF Mono","JetBrains Mono","Fira Code",Menlo,Consolas,monospace;
--bg:#fff;--ink:#1a1a1a;--muted:#5c5c5c;--rule:#e0ddd6;--blue:#0072B2;--green:#009E73;--verm:#D55E00;--orange:#E69F00;
--blue-bg:#eef6fb;--green-bg:#edf8f4;--verm-bg:#fcf0e8;--orange-bg:#fdf6e6;--code-bg:#0c0c0c;--code-ink:#d4d4d4;color-scheme:light}
*{box-sizing:border-box}
html,body{height:100%;margin:0}
body{font-family:var(--serif);background:var(--bg);color:var(--ink);line-height:1.65;font-size:16px}
a{color:var(--blue)}
code{font-family:var(--mono);font-size:.84em;background:#f4f3f0;padding:0 3px;border-radius:2px;overflow-wrap:anywhere}
.shell{display:flex;height:100%}
.paper{flex:1;min-width:0;overflow-y:auto}
.inner{max-width:880px;margin:0 auto;padding:2.2rem 1.4rem 6rem}
.brand{font-size:.74rem;text-transform:uppercase;letter-spacing:.14em;color:var(--muted);margin-bottom:1.2rem}
h1{font-size:1.75rem;font-weight:500;line-height:1.2;margin:0 0 .4rem}
h2{font-size:1.3rem;font-weight:500;border-bottom:2px solid var(--rule);padding-bottom:.25rem;margin:2.6rem 0 .8rem;scroll-margin-top:4.5rem}
h3{font-size:1.02rem;font-weight:500;margin:1.6rem 0 .5rem}
p{margin:0 0 .75rem}
.sub{color:var(--muted);margin-bottom:1.2rem}
.ledger{display:grid;grid-template-columns:repeat(4,1fr);gap:.6rem;border:1px solid var(--rule);padding:.9rem 1.1rem;margin:1rem 0}
.ledger .n{font-size:1.5rem;font-weight:500;line-height:1.15}
.ledger .l{font-size:.76rem;color:var(--muted);line-height:1.35}
.boxes{display:grid;grid-template-columns:1fr 1fr;gap:.8rem;margin:1rem 0}
.box{border:1px solid var(--rule);border-left:4px solid var(--c);background:var(--b);padding:.7rem 1rem}
.box h4{margin:0 0 .3rem;font-size:.72rem;letter-spacing:.09em;text-transform:uppercase}
.box ul{margin:0;padding-left:1.1rem}
.box li{font-size:.9rem;line-height:1.45;margin:.3rem 0}
.box.yes{--c:var(--blue);--b:var(--blue-bg)}
.box.no{--c:var(--orange);--b:var(--orange-bg)}
.notice{border:1px solid var(--verm);background:var(--verm-bg);padding:.6rem 1rem;font-size:.9rem;margin:1rem 0}
.toolbar{position:sticky;top:0;background:var(--bg);border-bottom:1px solid var(--rule);padding:.6rem 0;z-index:5;display:flex;gap:.6rem;align-items:center}
.toolbar input[type=search]{flex:1;min-width:0;font-family:var(--mono);font-size:.82rem;padding:.45rem .65rem;border:1px solid var(--rule);background:#fff;color:var(--ink)}
.toolbar label{font-size:.78rem;color:var(--muted);white-space:nowrap;display:flex;align-items:center;gap:.3rem}
.hits{font-size:.76rem;color:var(--muted);white-space:nowrap}
.toc{columns:2;column-gap:2rem;padding-left:1.1rem;font-size:.92rem}
.card{border:1px solid var(--rule);border-left:4px solid var(--blue);padding:.85rem 1.1rem;margin:.9rem 0;scroll-margin-top:4.5rem}
.card.def{border-left-color:var(--green)}
.card.active{background:var(--blue-bg)}
.card-head{display:flex;flex-wrap:wrap;gap:.3rem .6rem;align-items:baseline}
.card-title{font-weight:500;font-size:1.02rem}
.kind{font-size:.68rem;letter-spacing:.09em;text-transform:uppercase;color:var(--blue)}
.card.def .kind{color:var(--green)}
.refs{margin-left:auto;font-size:.76rem;color:var(--muted)}
.row{display:grid;grid-template-columns:6.6rem minmax(0,1fr);gap:.6rem;margin:.35rem 0;align-items:baseline}
.row .k{font-size:.66rem;font-weight:700;text-transform:uppercase;letter-spacing:.07em;color:var(--muted)}
.row .v{font-size:.93rem;line-height:1.5}
.row.not .k{color:var(--verm)}
.foot{display:flex;flex-wrap:wrap;gap:.45rem;align-items:center;margin-top:.55rem}
button.lean{font-family:var(--mono);font-size:.76rem;background:#fff;color:var(--ink);border:1px solid var(--rule);padding:5px 10px;cursor:pointer;max-width:100%;overflow-wrap:anywhere;text-align:left}
button.lean:hover,button.lean:focus-visible{border-color:var(--blue);color:var(--blue)}
.chip{font-size:.64rem;letter-spacing:.04em;text-transform:uppercase;border:1px solid;border-radius:999px;padding:1px 8px;white-space:nowrap}
.chip.ok{color:#007354;border-color:#86d3ba;background:var(--green-bg)}
.chip.na{color:#6b6b6b;border-color:#cfcbc2;background:#f6f5f2}
.chip.bad{color:#a94a00;border-color:#f0ad7a;background:var(--verm-bg)}
.tblwrap{overflow-x:auto;margin:.4rem 0 1rem}
table{border-collapse:collapse;width:100%;font-size:.82rem}
th,td{border-bottom:1px solid #eceae4;padding:.4rem .5rem;text-align:left;vertical-align:top;line-height:1.5}
th{font-size:.66rem;letter-spacing:.07em;text-transform:uppercase;color:var(--muted)}
td code{font-size:.74rem}
td:first-child code{white-space:nowrap;overflow-wrap:normal}
details{margin:.5rem 0}
summary{cursor:pointer;font-weight:500}
.mod-doc{white-space:pre-wrap;font-size:.84rem;color:var(--muted);margin:.4rem 0}
.decls{list-style:none;margin:0;padding:0;font-family:var(--mono);font-size:.76rem}
.decls li{display:grid;grid-template-columns:5.4rem minmax(0,1fr) auto;gap:.5rem;padding:2px 0;border-bottom:1px solid #f1efea;align-items:center}
.decls .k{color:var(--muted)}
.decls button{all:unset;cursor:pointer;overflow-wrap:anywhere}
.decls button:hover,.decls button:focus-visible{color:var(--blue);text-decoration:underline}
.panel{width:0;min-width:0;flex-shrink:0;background:var(--code-bg);color:var(--code-ink);display:flex;flex-direction:column;overflow:hidden;visibility:hidden;transition:width .2s,min-width .2s,visibility .2s}
.panel.open{width:50%;min-width:420px;visibility:visible}
.phead{display:flex;gap:8px;align-items:center;justify-content:space-between;padding:9px 14px;border-bottom:1px solid #242424;font-family:var(--mono);font-size:.78rem}
.pfile{color:#9a9a9a;overflow:hidden;text-overflow:ellipsis;white-space:nowrap;min-width:0}
.pbtns{display:flex;gap:6px;flex-shrink:0}
.pbtns button{font-family:var(--mono);font-size:.74rem;color:#bbb;background:none;border:1px solid #383838;padding:3px 9px;cursor:pointer}
.pbtns button:hover:enabled{color:#56B4E9;border-color:#56B4E9}
.pbtns button:disabled{opacity:.35;cursor:default}
.pmeta{padding:7px 14px;border-bottom:1px solid #1d1d1d;font-family:var(--mono);font-size:.72rem;color:#8a8a8a}
.pmeta b{color:#d4d4d4;font-weight:600}
.pbody{flex:1;overflow:auto;padding:10px 0 40vh;font-family:var(--mono);font-size:.78rem;line-height:1.6}
.ln{display:flex;padding-right:14px}
.ln i{flex:0 0 3.6rem;text-align:right;padding-right:.8rem;color:#4d4d4d;font-style:normal;user-select:none}
.ln span.c{white-space:pre-wrap;overflow-wrap:anywhere;min-width:0}
.ln.hl{background:#17212a}
.ln.stmt{background:#1c2c38;box-shadow:inset 3px 0 0 #56B4E9}
.t-cm{color:#7c8b7a;font-style:italic}.t-kw{color:#c586c0}.t-nm{color:#dcdcaa}.t-ty{color:#4ec9b0}.t-num{color:#b5cea8}.t-str{color:#ce9178}
.ref{color:#56B4E9;cursor:pointer;border-bottom:1px dotted #3d5a6e}
.ref:hover{border-bottom-color:#56B4E9}
@media (max-width:760px){
.panel{position:fixed;inset:0;z-index:20;transition:none}
.panel.open{width:100%;min-width:0}
.ledger{grid-template-columns:1fr 1fr}.boxes{grid-template-columns:1fr}.toc{columns:1}
.row{grid-template-columns:1fr;gap:0}.refs{margin-left:0}
.toolbar{flex-wrap:wrap}
}
@media (min-width:761px) and (max-width:1150px){.panel.open{width:56%;min-width:380px}}
"""

JS = r"""
(function(){
'use strict';
var DATA = JSON.parse(document.getElementById('data').textContent);
var MODS = DATA.modules, IDX = Object.create(null), SHORT = Object.create(null);
Object.keys(MODS).forEach(function(m){
  MODS[m].decls.forEach(function(d){
    var key = m + '.' + d.n; IDX[key] = {m:m, d:d};
    var s = d.n.split('.').pop();
    (SHORT[s] || (SHORT[s] = [])).push(key);
  });
});
var KW = new Set(('theorem lemma def abbrev structure class inductive instance where extends fun let have by match with if then else do return namespace end open variable import deriving noncomputable private protected at in from show calc section universe set_option attribute local mutual termination_by decreasing_by').split(' '));
var TY = new Set(['Nat','Int','Bool','Prop','Type','Sort','List','Array','ByteArray','ByteVec','Option','Fin','Finset','Fintype','String','UInt8','UInt32','UInt64','ZMod','Polynomial','Field']);
function esc(s){ return s.replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;').replace(/"/g,'&quot;'); }
function span(cls, s){ return '<span class="' + cls + '">' + esc(s) + '</span>'; }
function resolveIdent(tok, mod){
  if (IDX[mod + '.' + tok]) return mod + '.' + tok;
  if (IDX[tok]) return tok;
  var parts = tok.split('.'), hits = SHORT[parts[parts.length - 1]];
  if (!hits || tok.length < 6) return null;
  var same = hits.filter(function(k){ return IDX[k].m === mod; });
  if (same.length === 1) return same[0];
  return hits.length === 1 ? hits[0] : null;
}
var cache = Object.create(null);
function highlight(mod){
  if (cache[mod]) return cache[mod];
  var lines = MODS[mod].src.split('\n'), depth = 0, out = [], afterDecl = false;
  for (var r = 0; r < lines.length; r++){
    var s = lines[r], i = 0, h = '';
    while (i < s.length){
      if (depth > 0){
        var j = i;
        while (j < s.length){
          if (s.startsWith('/-', j)){ depth++; j += 2; }
          else if (s.startsWith('-/', j)){ depth--; j += 2; if (!depth) break; }
          else j++;
        }
        h += span('t-cm', s.slice(i, j)); i = j; continue;
      }
      if (s.startsWith('/-', i)){ depth = 1; h += span('t-cm', '/-'); i += 2; continue; }
      if (s.startsWith('--', i)){ h += span('t-cm', s.slice(i)); break; }
      var c = s[i];
      if (c === '"'){
        var q = i + 1;
        while (q < s.length && s[q] !== '"'){ if (s[q] === '\\') q++; q++; }
        h += span('t-str', s.slice(i, q + 1)); i = q + 1; continue;
      }
      var m = /^[A-Za-z_\u00C0-\u024F\u0370-\u03FF][A-Za-z0-9_'!?\u00C0-\u024F\u0370-\u03FF]*(\.[A-Za-z_][A-Za-z0-9_'!?]*)*/.exec(s.slice(i));
      if (m){
        var tok = m[0];
        if (KW.has(tok)){ h += span('t-kw', tok); if (/^(theorem|lemma|def|abbrev|structure|class|inductive|instance)$/.test(tok)) afterDecl = true; }
        else if (afterDecl){ h += span('t-nm', tok); afterDecl = false; }
        else if (TY.has(tok)) h += span('t-ty', tok);
        else {
          var k = resolveIdent(tok, mod);
          h += k ? '<span class="ref" data-decl="' + esc(k) + '">' + esc(tok) + '</span>' : esc(tok);
        }
        i += tok.length; continue;
      }
      var n = /^[0-9]+/.exec(s.slice(i));
      if (n){ h += span('t-num', n[0]); i += n[0].length; continue; }
      h += esc(c); i++;
    }
    out.push(h);
  }
  cache[mod] = out;
  return out;
}
var panel = document.getElementById('panel'), body = document.getElementById('pbody'),
    pfile = document.getElementById('pfile'), pmeta = document.getElementById('pmeta'),
    bBack = document.getElementById('b-back'), bMode = document.getElementById('b-mode'), bClose = document.getElementById('b-close');
var history_ = [], current = null, wholeFile = true;
function chip(d){
  return d.a ? '<span class="chip ok">axiom audit: standard three only</span>'
             : '<span class="chip na">not in the #print axioms list</span>';
}
function render(){
  var e = IDX[current], m = e.m, d = e.d, lines = highlight(m);
  var from = wholeFile ? 0 : d.doc, to = wholeFile ? lines.length - 1 : d.end;
  var h = '';
  for (var i = from; i <= to; i++){
    var cls = (i >= d.line && i <= d.stmt) ? ' stmt' : ((i >= d.doc && i <= d.end) ? ' hl' : '');
    h += '<div class="ln' + cls + '" data-l="' + (i + 1) + '"><i>' + (i + 1) + '</i><span class="c">' + (lines[i] || ' ') + '</span></div>';
  }
  body.innerHTML = h;
  pfile.textContent = 'FlashProveNext/' + m + '.lean:' + (d.line + 1);
  pmeta.innerHTML = '<b>' + esc(d.n) + '</b> · ' + esc(d.k) + ' · lines ' + (d.line + 1) + '–' + (d.end + 1) +
    ' · sha256 ' + esc(MODS[m].sha) + '… · ' + chip(d);
  bMode.textContent = wholeFile ? 'declaration only' : 'whole file';
  bBack.disabled = history_.length === 0;
  var first = body.querySelector('.ln[data-l="' + (Math.max(from, d.doc) + 1) + '"]');
  body.scrollTop = first ? Math.max(0, first.offsetTop - body.offsetTop - 24) : 0;
}
function show(key, push){
  if (!IDX[key]) return;
  if (push && current && current !== key) history_.push(current);
  current = key; panel.classList.add('open'); render();
  document.querySelectorAll('.card.active').forEach(function(c){ c.classList.remove('active'); });
  var card = document.querySelector('.card[data-decl="' + CSS.escape(key) + '"]');
  if (card) card.classList.add('active');
  try { history.replaceState(null, '', '#' + encodeURIComponent(key)); } catch (err) {}
}
function close(){
  panel.classList.remove('open');
  document.querySelectorAll('.card.active').forEach(function(c){ c.classList.remove('active'); });
}
bBack.addEventListener('click', function(){ if (history_.length) show(history_.pop(), false); });
bMode.addEventListener('click', function(){ wholeFile = !wholeFile; if (current) render(); });
bClose.addEventListener('click', close);
document.addEventListener('keydown', function(ev){ if (ev.key === 'Escape') close(); });
document.addEventListener('click', function(ev){
  var el = ev.target.closest('[data-open]') || ev.target.closest('.ref');
  if (el) show(el.getAttribute('data-open') || el.getAttribute('data-decl'), true);
});
/* declaration index: built lazily per module */
function fillList(det){
  var ul = det.querySelector('ul.decls'), m = det.getAttribute('data-mod');
  if (ul.childElementCount) return;
  var h = '';
  MODS[m].decls.forEach(function(d){
    var key = m + '.' + d.n;
    h += '<li data-name="' + esc(key.toLowerCase()) + '" data-a="' + (d.a ? 1 : 0) + '"><span class="k">' + esc(d.k) +
      '</span><button type="button" data-open="' + esc(key) + '">' + esc(d.n) + '</button>' +
      (d.a ? '<span class="chip ok">audited</span>' : '<span></span>') + '</li>';
  });
  ul.innerHTML = h;
}
var mods = Array.prototype.slice.call(document.querySelectorAll('details[data-mod]'));
mods.forEach(function(det){ det.addEventListener('toggle', function(){ if (det.open) fillList(det); }); });
var search = document.getElementById('search'), only = document.getElementById('audited-only'),
    hits = document.getElementById('hits'), cards = Array.prototype.slice.call(document.querySelectorAll('.card[data-search]'));
function applyFilter(){
  var q = search.value.trim().toLowerCase(), a = only.checked, active = q !== '' || a;
  var nCards = 0, nDecls = 0;
  cards.forEach(function(c){
    var ok = (!q || c.getAttribute('data-search').indexOf(q) >= 0) && (!a || c.getAttribute('data-a') === '1');
    c.hidden = !ok; if (ok) nCards++;
  });
  mods.forEach(function(det){
    if (active) fillList(det);
    var any = 0;
    det.querySelectorAll('li').forEach(function(li){
      var ok = (!q || li.getAttribute('data-name').indexOf(q) >= 0) && (!a || li.getAttribute('data-a') === '1');
      li.hidden = !ok; if (ok) any++;
    });
    if (active){ det.hidden = any === 0; det.open = q !== '' && any > 0; nDecls += any; }
    else { det.hidden = false; det.open = false; }
  });
  hits.textContent = active ? nCards + ' cards · ' + nDecls + ' declarations' : '';
}
search.addEventListener('input', applyFilter);
only.addEventListener('change', applyFilter);
function fromHash(){
  if (location.hash.length < 2) return;
  var k = ''; try { k = decodeURIComponent(location.hash.slice(1)); } catch (err) {}
  if (IDX[k]) show(k, false);
}
window.addEventListener('hashchange', fromHash);
fromHash();
})();
"""


def e(s: str) -> str:
    return html.escape(s, quote=True)


def card_html(mods: dict, card: dict, missing: list[str]) -> str:
    hit = resolve(mods, card["decl"])
    rows = "".join(
        f'<div class="row{" not" if k == "Does not say" else ""}"><span class="k">{e(k)}</span>'
        f'<span class="v">{e(v)}</span></div>' for k, v in card["rows"])
    refs = ["Paper " + card["paper"]] if card.get("paper") else []
    ref_html = " · ".join([e(r) for r in refs] + [f'<a href="../specs/{e(f)}">{e(n)}</a>' for n, f in card.get("specs", [])])
    search = " ".join([card["title"], card["decl"]] + [v for _k, v in card["rows"]]).lower()
    if hit is None:
        missing.append(card["decl"])
        kind, key, button, chip, audited = "missing", "", "", '<span class="chip bad">declaration not found in the current sources</span>', 0
    else:
        mod, d = hit
        kind, key = d["kind"], f"{mod}.{d['name']}"
        button = f'<button type="button" class="lean" data-open="{e(key)}">{e(key)} →</button>'
        audited = int(d["audited"])
        chip = ('<span class="chip ok" title="lean/check.sh fails on any other axiom">axiom audit: propext, '
                'Classical.choice, Quot.sound only</span>' if audited else
                '<span class="chip na">definition: not in the #print axioms list</span>')
    css = "card" if kind in ("theorem", "lemma") else "card def"
    return (f'<article class="{css}" data-decl="{e(key)}" data-a="{audited}" data-search="{e(search)}">'
            f'<div class="card-head"><span class="kind">{e(kind)}</span><span class="card-title">{e(card["title"])}</span>'
            f'<span class="refs">{ref_html}</span></div>{rows}<div class="foot">{button}{chip}</div></article>')


def build_page(mods: dict, tm: dict) -> tuple[str, list[str], list[str]]:
    missing: list[str] = []
    warnings: list[str] = []
    n_mod = len(mods)
    n_audit = sum(len(m["audited"]) for m in mods.values())
    n_decl = sum(len(m["decls"]) for m in mods.values())
    n_thm = sum(1 for m in mods.values() for d in m["decls"] if d["kind"] in ("theorem", "lemma"))
    v21 = [name for name in V21_MODULES if name in mods]
    n_v21_audit = sum(len(mods[name]["audited"]) for name in v21)
    if tm["stated"] != (n_mod, n_audit):
        warnings.append(f"lean/THEOREM.md states (modules, audited) = {tm['stated']}, sources have ({n_mod}, {n_audit})")
    for m in mods.values():
        warnings += [f"unresolved #print axioms target {u}" for u in m["unresolved_audits"]]
    check_sh = (LEAN_DIR / "check.sh").read_text(encoding="utf-8")
    listed = re.search(r'^MODULES="([^"]*)"', check_sh, re.M)
    if not listed or set(listed.group(1).split()) != set(mods):
        warnings.append("lean/check.sh MODULES differs from lean/FlashProveNext/*.lean")
    if any(re.search(r"\bsorry\b", "\n".join(strip_comments(m["lines"]))) for m in mods.values()):
        warnings.append("a source file contains `sorry` outside comments")

    parts: list[str] = []
    parts.append('<div class="brand">FlashProve-Next · Lean statements</div>')
    parts.append("<h1>What the Lean library states, in words beside the code</h1>")
    parts.append('<p class="sub">Select a card, or any declaration name, to open its Lean source on the right. '
                 'The words are a reading aid.  The Lean statement is what the kernel checks, and definitions '
                 'mean only what they define.</p>')
    parts.append(f'<p>Of the {n_audit:,} audited declarations, {n_audit - n_v21_audit:,} in {n_mod - len(v21)} modules '
                 f'support the deployed v2.0 system and {n_v21_audit:,} in {len(v21)} standalone v2.1 protocol modules '
                 '(' + ", ".join(f"<code>{e(name)}</code>" for name in v21) + ') are not yet connected to the circuit.</p>')
    parts.append('<div class="ledger">' + "".join(
        f'<div><div class="n">{n:,}</div><div class="l">{e(label)}</div></div>' for n, label in (
            (n_mod, "modules in lean/FlashProveNext/"), (n_decl, "named declarations"),
            (n_thm, "theorems and lemmas"), (n_audit, "#print axioms audits"))) + "</div>")
    parts.append(
        '<div class="boxes"><div class="box yes"><h4>What is machine-checked</h4><ul>'
        "<li>Sumcheck, LogUp and spot-check bounds as counting statements.</li>"
        "<li>Masking identities for one transcript, including upper-block Reed–Solomon and causal multi-round masking.</li>"
        "<li>Executable byte verifiers for relations 1, 2, 3, 4 and 5, and what their acceptance implies about "
        "the parsed bytes and typed equations.  The relation-2 verifier is a formal model of the deployed verifier, "
        "cross-checked against the detached Python verifier on 12 vector cases.</li>"
        "<li>Conditional lifetime soundness and multi-round simulator bounds resting on explicit assumption records.</li>"
        "<li>Algebra and exact counts for the v2.1 design: stratified sampling, the folded GEMM, the per-cell box and "
        "the sampling layer, with their premises as hypotheses.  These four modules stand alone.</li></ul></div>"
        '<div class="box no"><h4>What these cards do not give you</h4><ul>'
        "<li>No proof that the Python circuit compiler lowers to the abstract WeldedInference predicate; "
        "ir_correspondence is an explicit hypothesis in Rel2CryptoAssumptions.</li>"
        "<li>No unconditional soundness theorem for any shipped verifier.</li>"
        "<li>No theorem about the Python prover, the Rust verifier or the GPU kernels.</li>"
        "<li>No Merkle-root random-oracle programming inside the simulator model.</li></ul></div></div>")
    new_mods = sorted(set(mods) - CARD_AUTHOR_MODULES)
    if new_mods:
        parts.append('<div class="notice"><b>Newer than the cards.</b> These modules were added after the plain-English '
                     "cards were written: " + ", ".join(f"<code>{e(m)}</code>" for m in new_mods) +
                     ".  They may prove more than the box above says.  Their statements are in the tables and in "
                     "the declaration index below.</div>")
        warnings.append("modules without cards: " + ", ".join(new_mods))
    parts.append('<p>How to check the proofs yourself: <code>cd lean &amp;&amp; lake exe cache get &amp;&amp; bash check.sh</code>.  '
                 'The script builds every module, fails on <code>sorry</code> or <code>native_decide</code>, fails on any '
                 'axiom beyond <code>propext</code>, <code>Classical.choice</code> and <code>Quot.sound</code>, and runs '
                 'the golden-vector comparisons.  The full assumptions are in <a href="THEOREM.md">THEOREM.md</a>.  '
                 'Section numbers marked "Paper" refer to <a href="../paper/main.pdf">paper/main.pdf</a>.</p>')
    parts.append('<div class="toolbar"><input id="search" type="search" placeholder="Filter cards and declarations '
                 '(name, module or word)" aria-label="Filter cards and declarations"/>'
                 '<label><input id="audited-only" type="checkbox"/> audited only</label><span class="hits" id="hits"></span></div>')
    toc = [(s["id"], s["title"]) for s in SECTIONS] + [("inventory", "8. Inventory from THEOREM.md"),
                                                       ("index", "9. Every declaration, by module")]
    parts.append('<ul class="toc">' + "".join(f'<li><a href="#sec-{e(i)}">{e(t)}</a></li>' for i, t in toc) + "</ul>")
    for sec in SECTIONS:
        parts.append(f'<h2 id="sec-{e(sec["id"])}">{e(sec["title"])}</h2><p>{e(sec["intro"])}</p>')
        parts += [card_html(mods, c, missing) for c in sec["cards"]]

    parts.append('<h2 id="sec-inventory">8. Inventory from THEOREM.md</h2><p>These tables are converted from '
                 '<a href="THEOREM.md">THEOREM.md</a> when the page is built.  Mathematics is shown as plain text; '
                 "the Markdown file is the authoritative rendering.</p>")
    for table in tm["tables"]:
        head = "".join(f"<th>{md_inline(c)}</th>" for c in table["header"])
        body_rows = "".join("<tr>" + "".join(f"<td>{md_inline(c)}</td>" for c in row) + "</tr>" for row in table["rows"])
        parts.append(f'<details><summary>{md_inline(table["heading"])} ({len(table["rows"])} rows)</summary>'
                     f'<div class="tblwrap"><table><thead><tr>{head}</tr></thead><tbody>{body_rows}</tbody></table></div></details>')

    parts.append('<h2 id="sec-index">9. Every declaration, by module</h2>')
    for name, m in mods.items():
        parts.append(f'<details data-mod="{e(name)}"><summary>{e(name)}.lean · {len(m["decls"])} declarations · '
                     f'{len(m["audited"])} audits</summary><div class="mod-doc">{e(m["header"])}</div>'
                     '<ul class="decls"></ul></details>')

    data = {"modules": {
        name: {"sha": m["sha"], "src": "\n".join(m["lines"]),
               "decls": [{"n": d["name"], "k": d["kind"], "line": d["line"], "end": d["end"],
                          "stmt": d["stmt_end"], "doc": d["doc"], "a": int(d["audited"])} for d in m["decls"]]}
        for name, m in mods.items()}}
    # "<" never appears raw inside the data block, so no source text can close the element.
    blob = json.dumps(data, ensure_ascii=False, separators=(",", ":"), sort_keys=True).replace("<", "\\u003c")

    def sri(text: str) -> str:
        return "sha256-" + base64.b64encode(hashlib.sha256(text.encode("utf-8")).digest()).decode()

    csp = (f"default-src 'none'; style-src '{sri(CSS)}'; script-src '{sri(JS)}'; "
           "base-uri 'none'; form-action 'none'")
    page = (
        "<!DOCTYPE html>\n"
        "<!-- Generated by lean/scripts/build_statements_html.py.  Do not edit by hand. -->\n"
        '<html lang="en"><head><meta charset="utf-8"/>\n'
        '<meta name="viewport" content="width=device-width, initial-scale=1"/>\n'
        f'<meta http-equiv="Content-Security-Policy" content="{csp}"/>\n'
        "<title>FlashProve-Next: Lean statements in words beside code</title>\n"
        f"<style>{CSS}</style></head>\n"
        '<body><div class="shell"><main class="paper"><div class="inner">\n'
        + "\n".join(parts) +
        '\n</div></main><aside class="panel" id="panel" aria-label="Lean source">'
        '<div class="phead"><span class="pfile" id="pfile"></span><span class="pbtns">'
        '<button type="button" id="b-back" disabled>back</button>'
        '<button type="button" id="b-mode">declaration only</button>'
        '<button type="button" id="b-close" aria-label="Close the source panel">close</button></span></div>'
        '<div class="pmeta" id="pmeta"></div><div class="pbody" id="pbody"></div></aside></div>\n'
        f'<script type="application/json" id="data">{blob}</script>\n'
        f"<script>{JS}</script>\n</body></html>\n")
    return page, missing, warnings


def verify_page(page: str) -> list[str]:
    """Re-check the finished bytes: CSP hashes, no inline handlers, no external subresources."""
    errors: list[str] = []
    csp = re.search(r'http-equiv="Content-Security-Policy" content="([^"]+)"', page)
    if not csp:
        return ["no Content-Security-Policy"]
    styles = re.findall(r"<style>(.*?)</style>", page, re.S)
    scripts = re.findall(r"<script>(.*?)</script>", page, re.S)
    for label, blocks, directive in (("style", styles, "style-src"), ("script", scripts, "script-src")):
        if len(blocks) != 1:
            errors.append(f"expected exactly one <{label}> block, found {len(blocks)}")
            continue
        want = "sha256-" + base64.b64encode(hashlib.sha256(blocks[0].encode()).digest()).decode()
        if f"{directive} '{want}'" not in csp.group(1):
            errors.append(f"CSP {directive} hash does not match the <{label}> block")
    skeleton = re.sub(r"<script[^>]*>.*?</script>|<style>.*?</style>", "", page, flags=re.S)
    if re.search(r"<[^>]+\sstyle\s*=", skeleton):
        errors.append("inline style attribute (blocked by the CSP)")
    if re.search(r"<[^>]+\son[a-z]+\s*=", skeleton):
        errors.append("inline event handler (blocked by the CSP)")
    if re.search(r"<(?:img|link|iframe|object|embed|source|video|audio)\b|<[^a/][^>]*\ssrc\s*=", skeleton):
        errors.append("external subresource element")
    data = re.search(r'<script type="application/json" id="data">(.*?)</script>', page, re.S)
    try:
        json.loads(data.group(1) if data else "")
    except ValueError as exc:
        errors.append(f"embedded data is not valid JSON: {exc}")
    return errors


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n", 1)[0])
    ap.add_argument("--check", action="store_true", help="fail if lean/STATEMENTS.html is out of date")
    ap.add_argument("--allow-missing", action="store_true", help="write the page even if a card has no declaration")
    ap.add_argument("--out", type=Path, default=OUT)
    args = ap.parse_args(argv)
    mods = load_library()
    page, missing, warnings = build_page(mods, parse_theorem_md())
    errors = verify_page(page)
    for w in warnings:
        print(f"warning: {w}", file=sys.stderr)
    if missing:
        print("cards name declarations that do not exist (update SECTIONS): " + ", ".join(missing), file=sys.stderr)
        if not args.allow_missing:
            return 1
    if errors:
        for err in errors:
            print(f"error: {err}", file=sys.stderr)
        return 1
    if args.check:
        if not args.out.exists() or args.out.read_text(encoding="utf-8") != page:
            print("lean/STATEMENTS.html is out of date: run python3 lean/scripts/build_statements_html.py",
                  file=sys.stderr)
            return 1
        print("lean/STATEMENTS.html is current; CSP hashes verified")
        return 0
    args.out.write_text(page, encoding="utf-8")
    n_cards = sum(len(s["cards"]) for s in SECTIONS)
    print(f"wrote {args.out} ({len(page.encode()):,} bytes): {len(mods)} modules, "
          f"{sum(len(m['decls']) for m in mods.values())} declarations, "
          f"{sum(len(m['audited']) for m in mods.values())} axiom audits, {n_cards} cards; CSP hashes verified")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
