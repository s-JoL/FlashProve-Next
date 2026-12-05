# Known limits

Read this page before treating any proof as a security guarantee.

## 1. What a proof does not show

### Reply-token sampling

The v2.0 welded circuit does not verify how each reply token was selected. It verifies the logit of
the emitted token against `lm_head`, not that the token was the `argmax`, fell inside `top-p`, or
came from a keyed random draw.

A provider that holds the committed weights can therefore draft a reply with a smaller model and
run one honest forward pass of the committed model over that text. The proof will pass; the
provider still pays for one full forward pass of the committed model, not token-by-token
generation. A relay without the weights cannot perform this attack.

Protocol-level Lean theorems for sampling verification (`VariantASampling`) are included as a
standalone module; circuit integration is scheduled for v2.1.
No minimum length for hidden reasoning is enforced.

### Local cheats under spot checking

Embeddings are checked at every position, while attention, FFN/MoE, and output-head checks are
spot checks. Draws are stratified: the challenge picks attention and FFN units separately from
prompt positions and from decode (generated) positions, so a long prompt cannot dilute the checks
on generation ([`streaming_witness.py`](../prover/fpn_prover/runtime/streaming_witness.py),
`SoundnessProfileBudget`).

- **Development budget (`8 + 8 + 8`).** The benchmark receipts (dense cheating matrices, live vLLM
  HTTP, unified three-model) draw **8** attention units, **8** FFN/MoE units, and **8** output
  units per proof. The 8 attention draws split into **4 prompt + 4 decode**, and so do the 8 FFN
  draws. A defect confined to one attention or FFN stratum therefore faces only `m = 4` draws.
- **`HASH_GRADE_40` budget (`84 + 84 + 42`, `Q = 128`).** Attention and FFN each split into 42
  prompt + 42 decode draws, and the output pool has 42. For an independently challenged
  (`post_commit`) fixed commitment where every draw landing on a bad unit rejects, the calculated
  miss bound is `≤ 2^-42` per pool (`≤ 2^-40` combined) whenever at least half of a pool
  (`σ ≥ 1/2`) is bad. The memory / NI / 4k benchmark separately measured a `42.4 s` `Qwen3-4B`
  proof at this draw size in **non-interactive (`NI`, `challenge_mode = 0`)** mode, which does not
  defend against first-party grinding (see below).

Here `σ` is the **spoiled fraction** of one pool: the share of its units at which the committed
trace disagrees with the committed weights by more than the circuit's band, so that a draw landing
there rejects. The table is **calculated** from `(1 - σ)^m` under that assumption. It is a floor: if some draws on
spoiled units fail to reject, the real miss probability is higher.

| Spoiled share `σ` of a pool | `m = 4`: defect in one attention or FFN stratum (`8 + 8 + 8`) | `m = 8`: output pool, or a defect spread uniformly over prompt and decode (`8 + 8 + 8`) | `m = 42`: one `HASH_GRADE_40` pool |
|---|---:|---:|---:|
| 1 / 36 (~2.8 %) | 89 % | 80 % | 31 % |
| 10 % | 66 % | 43 % | 1.2 % |
| 25 % | 32 % | 10 % | 0.00057 % |
| 50 % | **6.25 %** | 0.39 % | `≤ 2^-42` (`< 2.3 × 10^-13`) |

Use the `m = 4` column for a cheat that touches only prompt positions or only generated positions
of one sublayer type (for example, a cheaper FFN used only during decode). The `m = 8` column
applies to the 8 output draws, or to an attention or FFN defect with the same spoiled fraction in
both the prompt and the decode stratum.

This trade-off was observed directly on the released unified circuit. In the unified dense
cheating matrix, `int4` on `Qwen3-4B` `down_proj` produced a proof accepted by all three verifiers
at 8 FFN draws (see [Quantization granularity](#quantization-granularity-int8-and-coarse-band-int4-escapes)).
In the unified three-model MoE cheats, quantizing only `expert 127` of 128 in `Qwen3-30B-A3B-FP8`
was hit on 2 of 8 independent challenges (the honest prover refused both, and all three verifiers
rejected the one forged proof tested).
Similarly, each attention draw sums over all committed prefix keys and values, but ties only one
drawn position's keys and values back to its layer input. Closing `σ < 1/2` (single-layer,
single-token, and single-expert cheats) via stratified daily draws and full-coverage audit tiers is
the core target of v2.1.

### Non-interactive (`NI`) mode and grinding

One-shot `NI` mode (`challenge_mode = 0`, demonstrated in the memory / NI / 4k benchmark) derives the draw seed directly from
`C_pre`, avoiding the second round-trip and extracting a `1.76 MiB` slice with `0.06 s` post-commit
activation release (at `1.04 %` online throughput retention, `704 B` max receipt, and `19.0 s/req`
amortized over `151.8 s` of batch proving in the 8-request run). Because a first-party provider
can re-salt `C_pre` before publishing it, `NI` mode at `HASH_GRADE_40` is **not** claimed to resist
first-party grinding. Against a provider that can try up to `2^64` re-salted commitments, the
union bound `2^64 · (1/2)^k ≤ 2^-41` needs `k = 105` draws per pool at `σ = 1/2`; the receipt
records this budget (`ni_grind_40_min_draws`) but no proof was run at it. Defending against the
provider itself requires `post_commit` mode (client-supplied `c_ext` after `C_pre`).

### Quantization granularity (`int8` and coarse-band `int4` escapes)

Committed weights are rounded to integers of magnitude at most 8,192 with one power-of-two scale
per block (`8 × 4,096`), and GEMM checks allow a fixed integer band. On the released unified
circuit, which does not capture dense `gate`/`up` outputs separately, the unified dense cheating
matrix ([receipt](../benchmarks/prover/results/c1_unified_qwen3_4b_rtx6000d.json)) rejected
`int4` on `k_proj`, `v_proj`, `o_proj`, and `up_proj` of `Qwen3-4B`, but **accepted an `int4`
`down_proj` forgery in all three verifiers** at 8 FFN draws. A companion analysis on an earlier
unified revision ([receipt](../benchmarks/prover/results/c1_int4_ffn_detectability_rtx6000d.json))
recorded **one accepted `int4` `up_proj` forgery**: `int4` on `up_proj` pushes only ~3.7 % of
coordinates outside the coarse `i14` band (`σ ≈ 0.20 < 1/2`; estimated miss probability `16.51 %`
at 8 draws and `6.13 × 10^-9` at 84). The same analysis estimated a `down_proj` miss probability
of only `2.2 × 10^-5` at 8 draws, but it states that it does not model the residual tolerance on
`down_proj` exactly; the observed escape shows that this estimate does not hold, and the
`down_proj` miss rate on the unified circuit is not yet characterized. The earlier
pre-unification dense circuit, which captured `gate`/`up` outputs separately, rejected all five
single-projection `int4` cases on `Qwen3-0.6B`. On the MoE side, the unified three-model run
rejected back-half expert `int4` and tampered FP8 scales. Finer-grained substitutions such as
single-projection `int8` also stay inside the coarse v2.0 bands and are **not** reliably caught in
v2.0. Tightening the grid and per-cell relative boxes is scheduled for v2.1.

### Withheld proofs and release provenance

A provider can always refuse to answer a challenge; the client must count any withheld, missing,
or late proof as a failed audit. Likewise, `model_id` proves consistency with whatever checkpoint
the operator committed—binding `model_id` to a named official release requires an independent
public release channel.

## 2. Coverage and serving limits

| Area | v2.0 status |
|---|---|
| End-to-end verified models (one `circuit_root`) | three checkpoints across two model families: `Qwen3-4B` (`bf16` dense), `gpt-oss-20b` (`mxfp4` MoE), `Qwen3-30B-A3B-FP8` (`fp8` block-scaled MoE); plus `Qwen3-0.6B` on the pre-unification dense circuit |
| Online throughput retention on 30B FP8 MoE | **43.7 %** in the unified three-model benchmark (`323.2` vs. `739.3 tok/s`), below our 50 % serving target; kept as-is for v2.0 and addressed by the v2.1 online-capture overhaul |
| Context lengths | 128–256-token profiles in the dense cheating matrices, live vLLM HTTP, and unified three-model benchmarks; one 4k proof (`t_pad = 4096`, `Qwen3-0.6B`, pre-unification circuit); no 16k–32k end-to-end run |
| Reference HTTP server defaults | Qwen3 chat template, 24 hidden system tokens, 128 hidden reasoning tokens, 32 strict-schema visible tokens, JSON Schema subset |
| Unsupported serving features | Speculative decoding, multimodal input, multi-GPU TP/PP/EP sharded proving |

## 3. Formal and empirical evidence gaps

- **Conditional Lean proofs.** Lean checks executable byte-to-typed refinement for a formal model
  of the Relation-2 verifier (cross-checked against the detached Python verifier on 12 vector
  cases) and conditional soundness/masking theorems under explicit assumption records ([`lean/THEOREM.md`](../lean/THEOREM.md)).
  Compiler lowering from Python to the decoded descriptor, adaptive Basefold proximity (`A-PCS`),
  and concrete Merkle hiding are not proved in Lean.
- **No full-transcript zero-knowledge proof** matching the concrete prover bytes message by
  message; timing, refusal codes, and withheld proofs are outside the ZK model.
- **Two verifier codebases, three builds.** The WebAssembly verifier is compiled from the Rust
  verifier. Only the pure-Python reference is a separate implementation, written by the same author.
- **Small honest sample.** Honest integer bands have been exercised on the benchmark runs (tens of
  proofs), not over millions of production prompts; no empirical false-rejection rate is measured.
- **No independent security audit.**

## 4. Cost and roadmap

Proving cost is the main practical barrier in v2.0. On the live vLLM HTTP server, the pure-Python
prove stage took **`45.2–51.9 s`** per `Qwen3-4B` request on an RTX 6000D, **334–383×** the
batch-amortized serving time of 8 concurrent requests (witness preparation excluded). In the
unified three-model benchmark, the same Python prover (`prover_engine = "python"`) took
`50.1 s` (`Qwen3-4B`), `114.2 s` (`gpt-oss-20b`), and `92.8 s` (`Qwen3-30B-A3B-FP8`) in the prove
stage, after `4.0 s`, `60.5 s`, and `41.7 s` of trace build and witness assembly. Python-side batching in the memory / NI / 4k benchmark gave only `1.02–1.20×`
wall-clock speedup across `B = 8` and `B = 16` due to host-side overhead.

Rather than reworking the Python prover host loop, v2.1 targets:

1. **Rust/CUDA prover + true GPU batching** to remove Python from the proving hot path and cut
   single-request proving latency.
2. **Tighter security tiers**: fine-grid per-cell relative boxes (closing the coarse-band
   `int4`/`int8` escapes in a stratified daily tier, and catching single-token / single-FP8-block
   cheats in a full-coverage audit tier) plus sampling-layer verification.
3. **Faster online capture**: pinned zero-copy page pools, zero-GIL notification, and device-side
   streaming sponge checkpoints targeting `≥ 85–90 %` live serving throughput retention.

## 5. Operation

- No standalone packaged client CLI yet; [`bench_c2_live_vllm_closed_loop_rtx6000d.py`](../benchmarks/prover/bench_c2_live_vllm_closed_loop_rtx6000d.py)
  serves as the reference client implementation.
- Store and spool files are loaded with Python `pickle` and hold secrets; restrict permissions to
  the service account only.
- This is research software.
