# Serving

Two processes run side by side: the HTTP server (which wraps stock vLLM) and the asynchronous
prover daemon.

## What you need

- Linux with an NVIDIA GPU, PyTorch, CuPy, and vLLM. Measured runs used vLLM 0.33 on an RTX 6000D
  (84 GB VRAM).
- Host memory: peak **process-tree PSS** was 24.1 GiB for `Qwen3-4B` at `B = 16` (memory / NI / 4k
  benchmark); peak **RSS** was 23.7 GiB for `Qwen3-4B`, 38.0 GiB for `Qwen3-30B-A3B-FP8`, and
  41.6 GiB for `gpt-oss-20b` (unified three-model benchmark, Python prover), and 52.0 GiB for
  `Qwen3-4B` in the pre-unification dense cheating matrix.
- A supported checkpoint (`Qwen3-4B` in `bf16`, `gpt-oss-20b` in `mxfp4`, or `Qwen3-30B-A3B-FP8`
  in block-scaled `fp8`). The reference HTTP server's default chat template targets Qwen3.
- The Rust verifier: `cargo build --release --manifest-path core/Cargo.toml --bin fpn-verify`.
  The prover daemon runs it on every proof before releasing it.

## Start

```bash
python3 integrations/vllm/fpn_vllm_server.py --model /path/to/checkpoint \
    --store /path/to/store --spool /path/to/spool --port 8199

python3 integrations/vllm/prover_daemon.py --model /path/to/checkpoint \
    --store /path/to/store --spool /path/to/spool
```

The store holds the model commitment and its salts; the spool carries queued proving jobs. Both
contain private data and are created mode `0700` / `0600`. Restrict access to the service account.
The server binds to `127.0.0.1` by default; place your own authentication and rate limiting in
front of it.

On first start the server commits the entire checkpoint and reconciles every tensor against the
safetensors files; subsequent starts load the stored commitment. Initial commitment took ~223–234 s
for Qwen3-4B, ~607 s for gpt-oss-20b, and ~987 s for Qwen3-30B-A3B-FP8 on RTX 6000D.

Set the hidden system prompt with `--system-prompt` on first start (the reference server commits up
to 24 tokens by default). The circuit is fixed by the public capacity profile: the server takes its
envelope from `PROFILE.public_env()` (`prover/fpn_prover/runtime/profile.py`), and that profile
alone determines the `circuit_root` that clients pin. The flags only bound serving within it:
start-up fails if `--max-model-len` (default 256) exceeds the profile's `t_pad` or `--priv-max-cot`
(default 128) exceeds the public reasoning envelope of 128 tokens. Strict-schema replies are
limited by the profile's `max_dfa_vis` (32 visible tokens).

## The API

| Call | Result |
|---|---|
| `GET /v1/fpn/model` | release channel name and `model_id` |
| `POST /v1/chat/completions` (also `/v1/responses`, `/v1/messages`) | reply, `fpn_provable`, and `fpn_receipt` (595 B) |
| `POST /v1/proofs/{proof_id}/challenge` with `{"c_pre": "…", "c_ext": "…"}` | `202` queued |
| `GET /v1/proofs/{proof_id}` | `200` 8 MiB proof; `202` pending; `428` unchallenged; `409` withheld |

- Sending `c_ext` with the completion request is refused (`400`). The challenge must follow the
  receipt.
- `c_ext` is 32 hex-encoded bytes and must not be all zero.
- Each receipt accepts one challenge; a second challenge returns `409`.
- Callers cannot send a `system` role because the hidden system prompt is fixed in `model_id`.
- Streaming (`"stream": true`) sends the receipt in the final SSE event.
- Pending receipts survive server restart and wait 600 s by default (`--awaiting-ttl-s`,
  `--max-awaiting`).

For multi-turn sessions the server returns `fpn_state_blob`: an encrypted 8,192-byte blob (10,924 B
in base64). Pass it back on the next turn.

## What the client must do

Never verify using values the server hands you as pins. Response headers such as `x-fpn-circuit-root`
and `x-fpn-stmt-digest` are debugging conveniences, not trust anchors.

1. Obtain `model_id` from a release channel the server does not control.
2. Compile the circuit descriptor and `circuit_root` locally from the public capacity profile using
   `compile_llm_v3_descriptor_and_root` in `prover/fpn_prover/circuit/llm_v3.py`. This needs no
   weights and no server data.
3. Keep the request tokens you sent and the visible reply tokens you received.
4. After the receipt arrives, draw 32 random bytes `c_ext` and post the challenge.
5. Rebuild `pub.bin` and compute `stmt_digest` from your own values.
6. Verify locally:

```bash
fpn-verify proof.fpn2 --circuit-desc desc.bin --public-inputs pub.bin \
    --circuit-root <hex you computed> --stmt-digest <hex you computed>
```

Accept only `VERIFIED` with exit code 0. Any missing pin fails closed. You can also drop the proof,
descriptor, and public inputs into the offline browser verifier in [`docs/index.html`](../docs/index.html).

7. Treat a withheld, missing, or late proof as a failed audit.

**No standalone packaged client yet.** The reference client flow (steps 2–6) lives in
[`bench_c2_live_vllm_closed_loop_rtx6000d.py`](../benchmarks/prover/bench_c2_live_vllm_closed_loop_rtx6000d.py).

## When a reply cannot be proved

The server answers `fpn_provable: false` with a reason and no receipt—for example, when a strict
schema reply hits `max_tokens`, exceeds the profile's `max_dfa_vis`, fails to emit a required tool call, or
leaves hidden reasoning unclosed past `--priv-max-cot`. A truncated reply is never certified as
schema-valid.

## Throughput planning

On Qwen3-4B, the live HTTP server kept 50.3 % of stock vLLM throughput (57.9 % for in-process full
online commitment). Across the three unified-circuit checkpoints, in-process online commitment kept
57.8 % on Qwen3-4B, 59.5 % on gpt-oss-20b, and 43.7 % on Qwen3-30B-A3B-FP8. Proving runs off the
serving path on one RTX 6000D with the Python prover: 45–52 s per live `Qwen3-4B` proof, and
50.1 s, 114.2 s, and 92.8 s per proof for the three checkpoints in the unified benchmark (plus
4.0 s, 60.5 s, and 41.7 s of trace build and witness assembly).
See [Performance](performance.md) before sizing a deployment.
