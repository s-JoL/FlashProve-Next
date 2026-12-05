# How it works

![The two-phase protocol](../docs/figures/fig1_system_protocol.svg)

## Three parties

- **Serving engine.** Stock vLLM runs the checkpoint in its native format (`bf16`, `fp8` block-scaled,
  or `mxfp4`), with full CUDA graphs, FlashAttention, prefix caching, continuous batching, and its
  own GPU sampler.
- **Prover daemon.** A separate process builds proofs after the reply has been sent.
- **Client.** It checks the proof on a CPU (or in a browser via WebAssembly). It holds no weights.

## Commit, once per model release

The provider hashes every tensor of the checkpoint into one salted Merkle tree: embeddings, all
projections of all layers, norms, router weights, every MoE expert, and the output head. A private
leaf fixes the hidden system prompt, the stop-token IDs, the model's shape and precision layout,
and a digest of the original checkpoint bytes. The root is the 32-byte `model_id`.

Proofs work over integers, so the tree holds a bounded integer image of the checkpoint: each weight
block (8 rows by 4,096 columns for projections) is rounded to integers of magnitude at most 8,192
with one power-of-two scale per block. The serving engine keeps running the native weights.

Before publishing `model_id`, the operator reconciles every committed integer against the
checkpoint files with no gap and no overlap, and checks the byte digest:

- Qwen3-4B (`bf16` dense): 4,022,468,096 scalars
- gpt-oss-20b (`mxfp4` MoE, 32 experts): 11,956,805,184 scalars (768 routed experts)
- Qwen3-30B-A3B-FP8 (`fp8` block-scaled MoE, 128 experts): 30,533,947,392 scalars (6,144 routed experts)

This reconciliation is operator-side. A client sees only the 32-byte `model_id` from a release
channel the server does not control. The client compiles the circuit descriptor itself from the
public capacity profile alone.

## Serve, per request

While vLLM generates, small GPU kernels copy the values the proof needs into a host page store.
They add no GPU synchronization, and compiled CUDA graphs replay them without Python callbacks.
When generation ends, the server commits the execution trace into `trace_root` and returns a
receipt of 595 bytes. Its hash is `C_pre`.

## Challenge, after the commitment

In the primary mode (`post_commit`), the client draws 32 random bytes, `c_ext`, and sends them
with `C_pre`. The seed that picks the checked units is `H(C_pre ‖ c_ext)`. The server cannot know
that seed while computing the reply, and each receipt accepts one challenge.

An optional non-interactive mode (`NI`, `challenge_mode = 0`) derives the seed directly from
`C_pre`, extracts a ~1.76 MiB compact proof slice after commitment, and frees the raw activation
pages in ~0.06 s (`0.040–0.066 s` across 8 requests; in that same run, online throughput kept
`1.04 %`, max receipt size was `704 B`, and proving averaged `19.0 s/req` over `151.8 s` of batch
proving). Under the current draw budget, `NI` does not protect against a first-party provider that
grinds commitments; use `post_commit` when defending against the provider itself.

## Prove, off the serving path

The prover opens the picked units from `model_id` and `trace_root` and proves one fixed unified
circuit—the same circuit descriptor and `circuit_root` for dense and MoE models alike:

![The welded circuit and where each cheat breaks it](../docs/figures/fig2_welded_circuit.svg)

- **Token chain.** Public request tokens and visible reply tokens are bound via `PublicHorner`.
- **Embeddings.** At **every position**, the first-layer input equals the committed embedding of
  that token.
- **Attention draws.** Recomputes `q`, `k`, `v` projections, normalization, and RoPE (including
  sliding windows, attention sinks, and YaRN scaling when enabled), sums over **all** committed
  keys up to that position, and matches the `softmax_lse` recorded from FlashAttention. Ties one
  drawn position's key and value back to its layer input, and checks the residual step through
  `o_proj`.
- **FFN / MoE draws.** Dense MLP is the `is_moe = 0` case of the same sublayer. For MoE models,
  the circuit checks router logits and top-k selection (reconciling true ties inside the certified
  error box while rejecting off-box swaps), then checks the active experts and the residual step to
  the next layer.
- **Output draws.** Checks that the emitted token's logit matches the committed `lm_head` row
  applied to the final normalized hidden state.
- **Strict JSON Schema.** When declared, a compiled byte automaton checks every visible token.

"Matches" means "falls inside a fixed integer band". Native floating-point kernels are not
bit-reproducible across batch shapes, so the circuit compares rounded activations against products
computed from the committed integer weights.

The output is an `FPN2` container of exactly 8,388,608 bytes (8 MiB), padded with zeros.

## Verify

The client rebuilds the statement from its own copy of the request tokens, visible reply tokens,
and challenge, then runs `fpn-verify` (Rust), the WebAssembly build (in a browser or wasmtime), or
the pure-Python reference. All three require the proof, the circuit descriptor, the public inputs,
the pinned `circuit_root`, and the pinned `stmt_digest`.

If a proof is withheld or never arrives, the client treats it as a failed audit.

## One step the circuit does not take

The circuit shows that the committed model **processed** the transcript at the checked units. It
does not prove that the committed model **chose** each reply token under a sampling rule. See
[What is proved](what-is-proved.md) and [Known limits](known-limits.md).
