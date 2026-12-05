# Reviewer Guide (`REVIEW.md`)

How to check **FlashProve-Next** on a laptop CPU in minutes, how every claim maps to code,
receipts, and Lean 4 theorems, and where the boundaries sit.

---

## 1. Ten-second orientation

- **What it does:** A closed-weight LLM API provider proves, off the serving path, that sampled
  parts of a request's execution agree with a committed full checkpoint (`model_id`), while vLLM
  keeps serving native `bf16`, `fp8`, or `mxfp4` weights with full CUDA graphs, FlashAttention,
  prefix caching, and continuous batching.
- **What is new in v2.0:**
  1. **One unified circuit across three checkpoints and two model families (unified three-model
     benchmark):** `Qwen3-4B` (`bf16` dense), `gpt-oss-20b` (`mxfp4` MoE, 32 experts), and
     `Qwen3-30B-A3B-FP8` (`fp8` block-scaled MoE, 128 experts) share one static `circuit_root`
     (`9baa4dc2…`) and fixed `8 MiB` `FPN2` container at the development draw budget
     (`8 + 8 + 8`, 128–256-token profile). With the Python prover in this repository
     (`prover_engine = "python"`), the prove stage takes `50.1 s`, `114.2 s`, and `92.8 s`, and
     the proofs verify in `359–366 ms` (Rust), `527–597 ms` (WASM), and `2.46–2.48 s` (Python) with
     no GPU and no weights. On the same circuit, a 14-case dense cheating matrix on `Qwen3-4B`
     rejects 13 cases in all three verifiers; the one escape is `int4` on `down_proj` at 8 FFN
     draws (boundary 3 below).
  2. **A real model proof in the repository:** [`demo/real_llm_bundle/`](demo/real_llm_bundle)
     holds an honest 8 MiB `Qwen3-4B` proof with its circuit descriptor, public inputs, and
     statement; `python3 demo/verify_real_llm_bundle.py` checks it on a laptop CPU.
  3. **Live vLLM closed loop + browser WASM verifier:** Full CUDA-graph capture, 595 B `post_commit`
     receipts, 12 honest live HTTP proofs across 10 positive scenario groups (concurrent prefix
     caching, streaming SSE, hidden `<think>` CoT, multi-turn encrypted `state_blob`, `tool_use`,
     strict function tool schemas, `max_tokens=0`, strict JSON Schema DFA, and restart durability)
     plus 1 negative schema forgery scenario and 6 pin-mismatch checks, alongside an offline
     browser verifier in [`docs/index.html`](docs/index.html) (`289 KB` WASM).
  4. **37 machine-checked Lean 4.29.1 modules (998 axiom-audited declarations):** 903 declarations
     in 33 modules behind the deployed system and 95 in 4 standalone v2.1 protocol modules. Zero
     `sorry`, zero `native_decide`, standard axioms only (`propext`, `Classical.choice`,
     `Quot.sound`), viewable side-by-side in [`lean/STATEMENTS.html`](lean/STATEMENTS.html).

---

## 2. Offline CPU checks (no GPU, no weights)

Browser WASM demo:

```bash
python3 -m http.server -d docs 8000   # open http://localhost:8000
node core/wasm/test_demo_bundle.mjs   # runs the same 289 KB WASM bundle (~10 ms steady / ~33 ms first call)
```

CLI verification of a real `Qwen3-4B` proof, the reference fixture, and test suites:

```bash
pip install numpy
cargo build --release --manifest-path core/Cargo.toml --bin fpn-verify
python3 demo/verify_real_llm_bundle.py   # real Qwen3-4B 8 MiB proof: Rust, Python and (with Node >= 18) WASM, plus tamper and pin rejections
python3 demo/run_v1_relation2_demo.py    # bundled fixture ends with "ALL v1.0 RELATION-2 CHECKS PASSED!"

cargo clippy --manifest-path core/Cargo.toml --all-targets -- -D warnings
cargo test --release --manifest-path core/Cargo.toml
cargo test --manifest-path core/wasm/Cargo.toml
PYTHONPATH=verifier/python python3 -W error -m unittest discover -s verifier/python/tests
```

Verify the Lean 4 library (requires `elan` and Mathlib cache):

```bash
cd lean && lake exe cache get && bash check.sh
```

Verify documentation, links, Lean declaration counts, and PDF sync:

```bash
python3 scripts/check_docs_and_tags.py
python3 lean/scripts/build_statements_html.py --check
```

---

## 3. Shortest formal reading path

Open [`lean/STATEMENTS.html`](lean/STATEMENTS.html) in a browser, then inspect:

1. **`Fpn2Rel2.verifyBytesRel2WithPublic_refines_typed`** ([`lean/FlashProveNext/Fpn2Rel2.lean`](lean/FlashProveNext/Fpn2Rel2.lean)) —
   Byte-to-typed equivalence for a formal model of the `FPN2 Relation 2 v2` verifier (cross-checked
   against the detached Python verifier on 12 vector cases), mandatory pin checks before descriptor
   decoding, `Q >= 128` unique-decoding floor, and canonical zero-padded encoding uniqueness.
2. **`Fpn2Rel2Soundness.rel2_publicHorner_binding`** & **`rel2Round_esc_card_le`**
   ([`lean/FlashProveNext/Fpn2Rel2Soundness.lean`](lean/FlashProveNext/Fpn2Rel2Soundness.lean)) —
   Field bridge into $E = \mathbb F_p[X]/(X^3-2)$, Schwartz–Zippel binding for `PublicHorner`
   token sequences, and per-round escape bounds at rate `1/8`, `Q >= 128`.
3. **`Fpn2EndToEnd.fpn2_rel2_v2_welded_inference_soundness`**
   ([`lean/FlashProveNext/Fpn2EndToEnd.lean`](lean/FlashProveNext/Fpn2EndToEnd.lean)) —
   Conditional lifetime soundness over the executable `verifyBytesRel2WithPublic` verifier under
   the explicit `Rel2CryptoAssumptions` record.
4. **`Fpn2EndToEnd.rel2_v2_zk_simulator_indistinguishable`** & **`MaskJoint.multiround_dep_independent`**
   ([`lean/FlashProveNext/MaskJoint.lean`](lean/FlashProveNext/MaskJoint.lean)) —
   Causal multi-round simulator indistinguishability for Libra masks and upper-block Reed–Solomon
   tail blinding (`rs_eval_joint_surjective`).
5. **v2.1 protocol-layer modules already formalized in Lean:** `StratifiedDaily`,
   `FoldGemmSoundness`, `L2SketchOrRelBox` (including exact finite-field counterexamples to
   universal $\ell_2$ sketch bounds), and `VariantASampling`. Their circuit integration is planned
   for v2.1; they are listed separately in [`lean/THEOREM.md`](lean/THEOREM.md).

---

## 4. Receipt provenance

The GPU receipts were frozen at different development snapshots and on three generations of the
circuit. Read every number against the circuit it ran on:

| Circuit generation | `circuit_root` | Receipts |
|---|---|---|
| **Pre-unification dense circuit** (separate dense MLP module `llm_v3_mlp`, since removed; captures dense `gate`/`up` outputs) | `9ac99547…` (development profile); `63ce2a27…` (`Qwen3-4B`, `HASH_GRADE_40` profile) | pre-unification dense cheating matrix; memory / NI / 4k |
| **Earlier unified revision** (dense and MoE in one circuit) | `9d9b07d5…` | live vLLM HTTP; `int4` FFN detectability analysis |
| **Released unified circuit** | `9baa4dc2…` | unified dense cheating matrix; unified three-model (Python prover); unified three-model MoE cheats; [`demo/real_llm_bundle/`](demo/real_llm_bundle) |

| Receipt | Benchmark and scope | Circuit | Snapshot (recorded `git_rev`) | Proving engine |
|---|---|---|---|---|
| [`c1_unified_qwen3_4b_rtx6000d.json`](benchmarks/prover/results/c1_unified_qwen3_4b_rtx6000d.json) | **Unified dense cheating matrix:** `Qwen3-4B` and `Qwen3-0.6B` commitments, 3 honest proofs, 14 attack cases (13 rejected; `int4` `down_proj` accepted) | released unified (`9baa4dc2…`) | `a5c4b96`; command recorded | **`python`**, recorded on each honest run (attack entries do not record an engine) |
| [`c3_python_honest_3fam_rtx6000d.json`](benchmarks/prover/results/c3_python_honest_3fam_rtx6000d.json) | **Unified three-model benchmark, honest runs:** `Qwen3-4B`, `gpt-oss-20b`, `Qwen3-30B-A3B-FP8`; throughput kept, trace build, witness, prove stage, three verifiers (cheats skipped) | released unified (`9baa4dc2…`) | `a5c4b96`; per-model runs merged into one file (`--merge-into`), so the recorded command is the last invocation | **`python`**, recorded per model |
| [`c3_unified_multifamily_rtx6000d.json`](benchmarks/prover/results/c3_unified_multifamily_rtx6000d.json) | **Unified three-model MoE cheats:** 7 MoE, FP8, and sink cheats plus cross-family impersonation; its honest timings (`41.0 / 80.2 / 78.2 s`) are superseded by the receipt above | released unified (`9baa4dc2…`) | not recorded (`""`) | **not recorded**; the tree selects `prover-rs` by default when its build is present |
| [`c1_full_model_rtx6000d.json`](benchmarks/prover/results/c1_full_model_rtx6000d.json) | **Pre-unification dense cheating matrix:** `Qwen3-0.6B/4B` commitment, 3 honest proofs, 14 attack cases (all rejected) | pre-unification dense (`9ac99547…`) | frozen pre-unification snapshot (`1b7487d`) | Python (snapshot predates the optional `prover-rs` engine); script path recorded |
| [`c1_int4_ffn_detectability_rtx6000d.json`](benchmarks/prover/results/c1_int4_ffn_detectability_rtx6000d.json) | **`int4` FFN detectability analysis** on `Qwen3-4B` (records 1 accepted `up_proj` escape) | earlier unified revision | same snapshot as the live vLLM HTTP run (`3e0c64c`) | Python; script description recorded |
| [`c2_live_vllm_closed_loop_rtx6000d.json`](benchmarks/prover/results/c2_live_vllm_closed_loop_rtx6000d.json) | **Live vLLM HTTP benchmark:** `Qwen3-4B`, 12 honest proofs across 10 positive groups, 1 negative group, 6 pin checks | earlier unified (`9d9b07d5…`) | earlier unified snapshot (`3e0c64c`) | Python (snapshot predates the optional engine); command not recorded |
| [`c4_batch_ni_longctx_rtx6000d.json`](benchmarks/prover/results/c4_batch_ni_longctx_rtx6000d.json) | **Memory / NI / 4k benchmark:** host PSS, one-shot `NI`, `HASH_GRADE_40` (`Qwen3-4B`, `NI`), 4k context (`Qwen3-0.6B`) | pre-unification dense (`63ce2a27…` and per-profile roots) | frozen pre-unification snapshot (`77502f8`) | Python (snapshot predates the optional engine); command template (`<sha>`) |

The recorded `git_rev` values name local development snapshots, not published commits; they
identify which snapshot produced a receipt and cannot be checked out from the public repository.

`prover_engine = "python"` means the Python prover in [`prover/`](prover) (with its CuPy GPU
kernels), not the optional Rust engine. The common-root claim across `Qwen3-4B`, `gpt-oss-20b`,
and `Qwen3-30B-A3B-FP8` rests on the two unified three-model receipts (`9baa4dc2…`). The bundled
proof in [`demo/real_llm_bundle/`](demo/real_llm_bundle) records the same `circuit_root` and
`prover_engine = "python"` in its `manifest.json`, and `demo/verify_real_llm_bundle.py` recomputes
both digests from the shipped bytes.

The pre-unification dense module is no longer in the tree, so the current drivers cannot
regenerate the pre-unification cheating-matrix or memory / NI / 4k receipts:
`bench_c1_full_model_rtx6000d.py` now proves on the released unified circuit, which is how
`c1_unified_qwen3_4b_rtx6000d.json` was produced. The 5 / 5 single-projection `int4` rejections
were observed on the pre-unification circuit; on the unified circuit, `int4` on `down_proj`
escaped in the dense matrix and `int4` on `up_proj` escaped once in the companion analysis
(boundary 3 below).

---

## 5. Explicit boundaries (read before trusting any claim)

1. **Conditional Lean proofs.** Lean proves executable byte refinement for a formal model of the
   Relation-2 verifier (`verifyBytesRel2WithPublic`, cross-checked against the detached Python
   verifier on 12 vector cases), field bridges, and conditional soundness/simulator theorems over
   explicit assumption records.
   Lowering from the Python circuit compiler (`prover/fpn_prover/circuit/llm_v3*.py`) to the
   decoded descriptor, Basefold proximity soundness (`A-PCS`), and Merkle hiding remain outside
   Lean. The compiler is checked by automated single-column perturbation scans, load-bearing
   constraint-deletion mutation tests (`tests/audit/test_llm_v3_soundness_audit.py`), and
   tri-verifier white-box forgery matrices.
2. **Sampling is not proved in v2.0.** The welded circuit does not verify that reply tokens were
   drawn by a sampling rule. A provider holding the weights can draft text with a smaller model and
   run one honest forward pass of the committed model over that text.
3. **Spot check and coarse-band escapes.** Every proof checks embeddings at all positions, and
   spot-checks attention, FFN/MoE, and output-head units. The development budget `8 + 8 + 8` splits
   attention and FFN into 4 prompt and 4 decode draws each, so a defect confined to one of those
   strata faces only `m = 4` draws (`6.25 %` miss at `σ = 1/2`). Under `post_commit`, 42 uniform
   draws per pool give a conditional miss bound of `≤ 2^-42` per pool when `σ ≥ 1/2` and every draw
   on a bad unit rejects. Localized cheats (`σ < 1/2`) can escape, and the checked-in receipts
   show three cases. In the unified dense cheating matrix (`c1_unified_qwen3_4b_rtx6000d.json`),
   `int4` on `Qwen3-4B` `down_proj` produced a forgery accepted by all three verifiers at 8 FFN
   draws. The companion analysis (`c1_int4_ffn_detectability_rtx6000d.json`, earlier unified
   revision) recorded one accepted `int4` `up_proj` forgery at 8 FFN draws (estimated miss
   `16.51 %` at 8 draws, `6.13 × 10^-9` at 84); its `down_proj` estimate (`2.2 × 10^-5` at 8
   draws) does not model the residual tolerance exactly and is contradicted by the observed
   escape, so the `down_proj` miss rate is not yet characterized. In the unified three-model MoE
   cheats, `int4_tail_expert_127` was hit in 2 of 8 challenges; the honest prover refused both,
   and the one forged proof tested was rejected.
4. **No independent security audit.** See [`guide/known-limits.md`](guide/known-limits.md) for the
   full list of open issues.
