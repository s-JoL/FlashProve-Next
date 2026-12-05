# What is proved

## What an accepted proof says

Take a proof that passes with your own pins: your `model_id`, your `circuit_root`, and a statement
built from your own tokens and your own challenge. It supports this claim:

> The provider committed to an execution trace before seeing your challenge. At the units your
> challenge selected, that trace agrees with the committed weights, within the circuit's integer
> bands, from your request tokens to the reply tokens you received.

"Committed weights" means the bounded integer image inside [`model_id`](how-it-works.md#commit-once-per-model-release),
not the raw `bf16`, `fp8`, or `mxfp4` bytes. Any change small enough to stay inside every checked
band passes.

It is a **spot check**, not full-layer verification. Knowledge soundness of the proof system turns
"the verifier accepts" into "the checked units agree". The spot check turns "the checked units
agree" into statistical evidence about the rest of the execution. How much evidence depends on the
draw budget and what fraction of the execution was spoiled.

## What is checked, and how often

| Check | Coverage per proof |
|---|---|
| Public request and visible reply match the token chain | every token |
| First-layer input equals the committed embedding of the token | every position |
| Strict JSON Schema byte automaton (when declared) | every visible token (up to 32) |
| Stop reason and stop token | the stop event |
| Multi-turn history matches `St_prev` | full history anchor |
| Attention over the full prefix (`q`, `k`, `v`, `o` tiles, QK-Norm/RoPE/SWA/Sinks, FlashAttention LSE, 1 KV producer) | 8 draws (`4` prompt + `4` generated) at the `8 + 8 + 8` development budget; 84 (`42 + 42`) in `HASH_GRADE_40` |
| Unified FFN / MoE sublayer (router top-k + active experts or dense MLP, residual weld) | 8 draws (`4` prompt + `4` generated) at the development budget; 84 (`42 + 42`) in `HASH_GRADE_40` |
| Terminal `final_norm` and output logit of emitted token against `lm_head` | 8 draws at the development budget; 42 in `HASH_GRADE_40` |

In `post_commit` mode, draws are fixed by `H(C_pre ‖ c_ext)` after the provider commits. Because
attention and FFN draws are split between prompt and generated positions, a defect confined to one
of those strata faces only 4 draws at the development budget.

## What is not checked

- **How a token was chosen.** The circuit does not verify greedy `argmax`, `top-p`, or keyed
  random sampling. A provider that holds the weights can draft a reply with a cheaper model and
  run one honest forward pass of the committed model over that text. The proof will pass. A relay
  without the weights cannot do this.
- **Units no draw picked.** See the [miss-probability table](known-limits.md#local-cheats-under-spot-checking).
- **Whether the committed model matches the advertisement.** `model_id` binds whatever the
  provider committed; an independent release channel must tie `model_id` to a named release.

## What was measured

On an RTX 6000D with real checkpoints, verified in isolated CPU subprocesses (`CUDA_VISIBLE_DEVICES=""`)
by Rust `fpn-verify`, WebAssembly (`wasmtime`), and the detached pure-Python reference. The
receipts ran on three generations of the circuit
([provenance](../REVIEW.md#4-receipt-provenance)):

- **Unified three-model benchmark** ([honest-run receipt](../benchmarks/prover/results/c3_python_honest_3fam_rtx6000d.json),
  released circuit, Python prover): `Qwen3-4B` (`bf16` dense), `gpt-oss-20b` (`mxfp4` MoE, 32
  experts), and `Qwen3-30B-A3B-FP8` (`fp8` block-scaled MoE, 128 experts) all proved honest
  executions under the **exact same** `circuit_root` (`9baa4dc2…`) and fixed `8 MiB` container,
  and all three verifiers accepted every honest proof in under 2.5 s. An earlier run on the same
  circuit ([receipt](../benchmarks/prover/results/c3_unified_multifamily_rtx6000d.json), proving
  engine not recorded) rejected every targeted MoE, FP8, sink, and cross-family cheat.
- **Unified dense cheating matrix** ([receipt](../benchmarks/prover/results/c1_unified_qwen3_4b_rtx6000d.json),
  released circuit, Python prover): on `Qwen3-4B`, with `Qwen3-0.6B` as the impersonator, 3/3
  honest runs accepted and **13 of 14** attack cases rejected by all three verifiers (12
  altered-model or witness forgeries plus 2 public request/reply edits on an existing proof). The
  one escape: an `int4` `down_proj` forgery was **accepted by Rust, WASM, and Python** at 8 FFN
  draws.
- **Pre-unification dense cheating matrix** ([receipt](../benchmarks/prover/results/c1_full_model_rtx6000d.json),
  `circuit_root = 9ac99547…`, no longer in the tree): the same 14 cases on `Qwen3-0.6B`, all
  rejected; this circuit captured dense `gate`/`up` outputs separately.
- **Companion `Qwen3-4B` `int4` FFN detectability analysis**
  ([receipt](../benchmarks/prover/results/c1_int4_ffn_detectability_rtx6000d.json), earlier unified
  revision): under the unified circuit, dense `gate`/`up` outputs are not captured separately, and `int4` on
  `up_proj` pushes only ~3.7 % of coordinates outside the coarse `i14` band (`σ ≈ 0.20 < 1/2`).
  The receipt records **one `Qwen3-4B` `int4` `up_proj` forgery accepted by Rust, WASM, and Python**
  at 8 FFN draws, with estimated miss probability `16.51 %` at 8 draws and `6.13 × 10^-9` at 84.
  Its `down_proj` estimate (`2.2 × 10^-5` at 8 draws) does not model the residual tolerance
  exactly and is contradicted by the `down_proj` escape above.
- **Live vLLM HTTP benchmark** ([receipt](../benchmarks/prover/results/c2_live_vllm_closed_loop_rtx6000d.json),
  earlier unified revision, `circuit_root = 9d9b07d5…`): 12 honest live HTTP proofs across 10 positive scenario
  groups accepted (concurrent prefix caching, streaming SSE, hidden `<think>` CoT, multi-turn state
  chaining, `tool_use`, strict function tools, `max_tokens=0`, JSON Schema DFA, and post-restart
  challenge recovery), plus 1 rejected JSON Schema forgery and 6 rejected pin-mismatch cases.
- **4k context check** ([memory / NI / 4k receipt](../benchmarks/prover/results/c4_batch_ni_longctx_rtx6000d.json),
  pre-unification dense circuit): one honest `t_pad = 4096` proof on **`Qwen3-0.6B`** (4,090 prompt tokens, `37.4 s`)
  accepted by all three verifiers; 50 % KV eviction on **`Qwen3-0.6B`** rejected by all three.

Released unified circuit (`9baa4dc2…`) unless marked *pre-unification*:

| What the dishonest provider did | Model(s) | Result (Rust / WASM / Python) |
|---|---|---|
| Answer with another model or checkpoint (unified dense matrix + unified cross-family swap) | Qwen3-0.6B claiming Qwen3-4B; same-shape checkpoint; Qwen3-30B-A3B-FP8 | 3 / 3 rejected |
| Quantize one projection (`k`, `v`, `o`, `up`, or `down`) to `int4` in all layers | Qwen3-4B (unified dense matrix) | **4 / 5 rejected; `down_proj` accepted** |
| Same, *pre-unification* dense circuit | Qwen3-0.6B | 5 / 5 rejected |
| Skip the middle 50 % of layers (self-consistent forward pass) | Qwen3-4B (unified dense matrix) | rejected |
| Evict the first 50 % of prompt tokens from KV cache | Qwen3-4B (unified dense matrix); Qwen3-0.6B (4k run, *pre-unification*) | 2 / 2 rejected |
| Quantize the back half of MoE experts to `int4` | gpt-oss-20b (16–31), Qwen3-30B-A3B-FP8 (64–127) | 2 / 2 rejected |
| Halve active MoE experts (`top-4 → top-2`, `top-8 → top-4`) | gpt-oss-20b, Qwen3-30B-A3B-FP8 | 2 / 2 rejected |
| Drop attention sinks | gpt-oss-20b | rejected |
| Tamper FP8 `scale_inv` power-of-two block scales | Qwen3-30B-A3B-FP8 | rejected |
| Quantize a single tail MoE expert (`expert 127` of 128) | Qwen3-30B-A3B-FP8 | 2 / 8 challenges hit; honest prover refused both; 1 forged proof tested & rejected |
| Tamper hidden system prompt, request tokens, or visible reply | Qwen3-4B (unified dense matrix) | 3 / 3 rejected |
| Forge a strict JSON Schema reply | Qwen3-4B (live HTTP, earlier unified revision) | rejected |
| Use non-canonical cache scale or inject nonzero RMSNorm padding | Qwen3-4B (unified dense matrix) | 2 / 2 rejected |

The `down_proj` row, the single-tail-expert row, and the `up_proj` analysis illustrate what spot
checking over coarse bands means in practice: cheats that affect fewer than half of the drawn
blocks can escape individual challenges.

## What the soundness argument rests on

- BLAKE2b and the Goldilocks Poseidon2 sponge behave as random oracles, and Merkle trees bind.
- Multi-PCS uses `Q = 128` queries at rate `1/8`, meeting the unique-decoding floor
  `(9/16)^128 ≤ 2^-106` without a list-decoding conjecture.
- Challenges come from the cubic extension `F_{p^3}` (`p = 2^64 - 2^32 + 1`, `|F_{p^3}| > 2^191.99`).
- The circuit compiler emits the constraints described here. This is checked by automated
  single-column perturbation scans, load-bearing constraint-deletion mutations (deleting key
  constraints turns `REJECTED` into `VERIFIED`), and white-box witness-only forgery tests—not
  proved in Lean.

## What Lean 4 covers

Lean 4.29.1 checks **37 modules and 998 axiom-audited declarations** (zero `sorry`, zero
`native_decide`, standard axioms only): 903 declarations in 33 modules behind the deployed system
and 95 in 4 standalone v2.1 protocol modules. The Relation-2 verifier in Lean is a formal model,
cross-checked against the detached Python verifier on 12 vector cases:

| Object | Machine-checked in Lean | Remaining obligations |
|---|---|---|
| Sumcheck and LogUp | false-to-true transition across the actual sumcheck round list (honest partial-sum model); joint `(γ, β)` lookup bound for fixed rows and injective tuples | AST degree, GKR root and mask interpretation, RLC and challenge wiring |
| Byte verifiers (Relations 1–5) | accepted bytes imply typed checks (including field equations for Relations 4–5 and mandatory pin checks for Relation 2) | complete soundness of executable verifiers |
| Relation-2 descriptor & openings | exact public inputs, phase challenges, group roots, root recomputation from complete logs, unique cells under near decoding, strict-prefix fold cancellation | source compiler lowering, full-trace binding, adaptive PCS proximity (`A-PCS`) |
| Production pool draws & lifetime bound | `≤ 2^-42` miss for 42 uniform complete draws in a half-bad pool (`σ = 1/2`), combined with accepted Relation-2 bytes under explicit assumption records (`Fpn2EndToEnd`) | joint draw law, full-trace leaf binding, wire replay and failure masses |
| Masking & abstract ZK | causal multi-round masking independence (`MaskJoint`), upper-block RS tail surjectivity, abstract Relation-2 simulator | correspondence to concrete prover bytes and Merkle hiding |
| v2.1 protocol modules (standalone) | stratified daily sampling (`StratifiedDaily`), folded GEMM soundness (`FoldGemmSoundness`), exact finite-field counterexamples to universal `ℓ2` sketch bounds (`L2SketchOrRelBox`), bucketed sampling (`VariantASampling`) | circuit integration planned for v2.1 |

Inspect statements beside their Lean source in [`lean/STATEMENTS.html`](../lean/STATEMENTS.html)
and the full assumption table in [`lean/THEOREM.md`](../lean/THEOREM.md).

## When to accept

Accept a proof only if all six hold:

1. You built the verifier yourself, or trust whoever built it.
2. `model_id` came from a release channel the server does not control.
3. You compiled `desc.bin` and `circuit_root` yourself from the public capacity profile.
4. You built `pub.bin` and `stmt_digest` from your own request tokens, reply tokens, and challenge.
5. In `post_commit` mode, you drew `c_ext` yourself after receiving `C_pre` and never reused it.
6. The verifier printed `VERIFIED` and exited with code 0.
