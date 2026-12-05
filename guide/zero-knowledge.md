# Zero knowledge

**Goal.** A client should learn nothing beyond what a standard chat API already returns, plus a
few salted hashes and a coarse capacity profile.

**Status.** The proof uses random blinding cells, masked sumcheck messages, salted Merkle leaves,
and fixed-size containers to pursue that goal. Lean checks causal multi-round masking and an
abstract simulator theorem for Relation 2 (`Fpn2EndToEnd.rel2_v2_zk_simulator_indistinguishable`),
and the unified three-model benchmark confirms one byte-identical circuit across dense and MoE
models. There is still **no machine-checked proof** that the full deployed prover transcript can be
simulated without secrets.
Treat full-transcript zero knowledge as a design property backed by partial formal proofs and
empirical checks.

![The boundary between public and hidden data](../docs/figures/fig3_zk_boundary.svg)

## Public

| Item | Why it is public |
|---|---|
| Request tokens, visible reply tokens | the client sent or received them |
| Finish reason, `max_tokens`, temperature, top-p | standard API fields |
| Token counts of the request and visible reply | they follow from the tokens |
| `model_id`, `trace_root`, `C_pre`, `St_prev`, `St_new` | salted 32-byte anchors |
| Nonces, `c_ext`, whether a schema is active, the schema's root | needed to verify the proof |
| Capacity profile | fixes the one unified circuit and its `circuit_root` |

## Hidden

- **The model:** weights, block scales, layer count, hidden width, head layout, dense vs. MoE
  topology, expert count, routed `topk_ids`, attention variant, and serving precision (`bf16`,
  `fp8`, `mxfp4`).
- **Special token IDs:** `eos_id`, `tool_end_id`, and `think_end_id`. They sit in the private
  configuration leaf under `model_id`, and the terminal stop token is stripped from the visible
  reply.
- **Private context:** the hidden system prompt and its length, hidden chain-of-thought text (and
  its length unless the API chooses to expose reasoning counts), and earlier turns.
- **Internal execution:** activations, KV cache contents, attention weights, logits, and other
  tenants sharing the serving batch.

## How hiding works

- Every committed vector carries random blinding cells, and every sumcheck round carries random
  masks.
- Merkle leaves are salted, with fresh salts per request.
- Every proof is padded with zeros to exactly 8,388,608 bytes (8 MiB), so container size leaks
  nothing.
- Dense and MoE architectures under the same profile compile to **one** static descriptor with
  one `circuit_root`.
- Multi-turn history returns to the server inside an encrypted `state_blob` of exactly 8,192 bytes.
  The next turn's public inputs contain none of the earlier chain of thought.

## What has been measured

| Check | Evidence |
|---|---|
| Qwen3-4B (`bf16` dense), gpt-oss-20b (`mxfp4` MoE), and Qwen3-30B-A3B-FP8 (`fp8` MoE) compile to the exact same `circuit_root` (`9baa4dc2…`) and 8 MiB container | unified three-model receipt |
| No-plaintext-block-reuse sanity check: the three proofs share no aligned nonzero 64-byte block after the header | unified three-model receipt |
| `eos_id` and `tool_end_id` do not appear in `pub.bin` | dense cheating matrix, live vLLM HTTP receipts |
| Turn 2 public inputs contain zero tokens from turn 1's hidden reasoning | live vLLM HTTP receipt, scenario S3 |
| `state_blob` is constant 8,192 bytes across turns, and tampering returns HTTP 400 | live vLLM HTTP receipt, scenario S3 |
| Hidden reasoning length cannot be recovered from `max_tokens - n_vis` on length finish | live vLLM HTTP receipt, scenario S2b |

These checks catch gross leaks. They do not prove that no side channel exists. The 64-byte block
check in particular is a coarse empirical test for verbatim plaintext reuse across proofs; masked
data can share no block and still leak, so it is not evidence of zero knowledge.

## What Lean covers

Lean checks that causal multi-round masking yields transcripts independent of the witness
(`MaskJoint.multiround_dep_independent`), that upper-block Reed–Solomon tail blinding is jointly
surjective (`MaskJoint.rs_eval_joint_surjective`), and that an abstract Relation-2 simulator is
indistinguishable under explicit hiding assumptions
(`Fpn2EndToEnd.rel2_v2_zk_simulator_indistinguishable`). Connecting that abstract protocol record
to the concrete Python/CUDA prover bytes remains outside Lean. [Spec 03](../specs/03-zero-knowledge.md)
gives the paper simulator argument.

## Channels outside any argument

- **Timing.** Capture and online commitment add latency that varies with model size and batch
  shape. No test bounds timing leakage.
- **Refusals.** When a reply cannot be proved, the server returns `fpn_provable: false` with a
  reason code. Some reasons follow from public limits; others—such as hidden reasoning not closing
  within its private budget—depend on hidden output.
- **Withheld proofs.** If the prover fails or rejects its own witness, the proof endpoint returns
  withheld, which may depend on hidden values.
- **Composition across many proofs.** No mechanized bound covers adaptive leakage across many
  proofs beyond the paper argument in Spec 03.

## If your weights must stay secret

This is research software and has not undergone an independent security audit. Test with open or
synthetic weights first.
