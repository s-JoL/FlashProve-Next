# Performance

All measured numbers come from checked-in JSON receipts under [`benchmarks/`](../benchmarks);
calculated numbers are labeled as such. Hardware is a single NVIDIA RTX 6000D (84 GB VRAM).

The receipts span three generations of the circuit. Section 5 maps each one to its circuit and
proving engine; read every number against that table.

| Benchmark (receipt) | Circuit (`circuit_root`) | Draw budget, context |
|---|---|---|
| Unified three-model, honest runs (`c3_python_honest_3fam_rtx6000d.json`) | released unified (`9baa4dc2…`) | `8 + 8 + 8`, `P256` (128–256 tokens) |
| Unified dense cheating matrix (`c1_unified_qwen3_4b_rtx6000d.json`) | released unified (`9baa4dc2…`) | `8 + 8 + 8`, 128–256 tokens |
| Unified three-model MoE cheats (`c3_unified_multifamily_rtx6000d.json`) | released unified (`9baa4dc2…`) | `8 + 8 + 8`, `P256` (128–256 tokens) |
| Live vLLM HTTP (`c2_live_vllm_closed_loop_rtx6000d.json`) | earlier unified revision (`9d9b07d5…`) | `8 + 8 + 8`, 128–256 tokens |
| Pre-unification dense cheating matrix (`c1_full_model_rtx6000d.json`) | pre-unification dense (`9ac99547…`) | `8 + 8 + 8`, 128–256 tokens |
| Memory / NI / 4k (`c4_batch_ni_longctx_rtx6000d.json`) | pre-unification dense (`63ce2a27…` and per-profile roots) | `8 + 8 + 8` and `84 + 84 + 42`; up to 4,096 tokens |

## 1. Online serving throughput

![Online throughput with capture on](../docs/figures/fig5_vllm_throughput.svg)

### Live vLLM HTTP loop (`Qwen3-4B`)

Full CUDA graphs, prefix caching, continuous batching, `fp32` GEMM accumulation, 8 concurrent
requests generating 128 tokens each (1,024 tokens total), timed until the receipt returns
([live vLLM HTTP receipt](../benchmarks/prover/results/c2_live_vllm_closed_loop_rtx6000d.json)):

| Mode | Tokens/s | Kept vs. stock | Runs |
|---|---:|---:|---|
| vLLM baseline (`stock_r32`) | 945.7 | 100 % | 1 |
| + zero-sync CUDA-graph capture | 845.8 | 89.4 % | 1 |
| + full in-process online commitment (`C_pre`) | 547.2 | 57.9 % | 1 |
| Live HTTP server (`fpn_vllm_server`) | 476.1 | 50.3 % | median of 3 (445.1, 476.1, 531.1) |

The baseline already disables reduced-precision `bf16` accumulation (`fp32` accumulation); an
earlier RTX 4070 Ti SUPER measurement on Qwen3-0.6B put that setting's cost at 1.2–2.7 %
([receipt](../benchmarks/prover/results/vllm_serving_overhead_qwen3_06b.json)).

### Across the three unified-circuit checkpoints

In-process full online `C_pre` under vLLM full CUDA graphs, 4 waves × 8 requests × 64 generated
tokens/request ([unified three-model receipt](../benchmarks/prover/results/c3_python_honest_3fam_rtx6000d.json)):

| Model | Precision / architecture | Stock (tok/s) | Online `C_pre` (tok/s) | Kept |
|---|---|---:|---:|---:|
| `Qwen3-4B` | `bf16` dense | 936.5 | 541.6 | 57.8 % |
| `gpt-oss-20b` | `mxfp4` MoE (32 experts, top-4) | 962.3 | 572.3 | 59.5 % |
| `Qwen3-30B-A3B-FP8` | `fp8` block-scaled MoE (128 experts, top-8) | 739.3 | 323.2 | **43.7 %** |

`Qwen3-30B-A3B-FP8` falls below 50 % because online `C_pre` hashing currently copies intermediate
buffers across the PCIe bus and runs host-serialized sponge steps. Moving that hashing to
device-side streaming checkpoints is planned for v2.1.

## 2. Commitment and proving cost

### Unified three-model runs (profile `P256`, `8 + 8 + 8` draws, released circuit `9baa4dc2…`)

From the [honest-run receipt](../benchmarks/prover/results/c3_python_honest_3fam_rtx6000d.json),
which records `prover_engine = "python"` for every model:

| Metric | `Qwen3-4B` | `gpt-oss-20b` | `Qwen3-30B-A3B-FP8` |
|---|---:|---:|---:|
| Reconciled checkpoint scalars | 4.02 B | 11.96 B | 30.53 B |
| One-time checkpoint commitment | 224.5 s | 621.4 s | 970.0 s |
| Offline trace build (`trace_build_s`) | 3.9 s | 10.0 s | 11.0 s |
| Statement and witness assembly (`witness_s`) | 0.1 s | 50.5 s | 30.7 s |
| Prove stage, one request (`prove_s`, `8 MiB FPN2`) | **50.1 s** | **114.2 s** | **92.8 s** |
| Proving engine | `python` | `python` | `python` |
| Peak prover VRAM (PyTorch allocator only) | 3.65 GiB | 16.41 GiB | 5.41 GiB |
| Peak host RSS | 23.7 GiB | 41.6 GiB | 38.0 GiB |

*Trace build* rebuilds the full execution trace from the captured pages and checks that its root
equals the online `C_pre`; *witness assembly* builds the statement and witness from that trace; the
*prove stage* runs the prover alone. `prover_engine = "python"` is the Python prover in
[`prover/`](../prover) with its CuPy GPU kernels, not the optional Rust engine. Prover VRAM comes
from `torch.cuda.max_memory_allocated()`, which counts the PyTorch allocator only; memory
allocated outside it (CuPy pools) is not included.

An earlier run on the same circuit
([receipt](../benchmarks/prover/results/c3_unified_multifamily_rtx6000d.json)) predates engine
logging; the tree that produced it selects the optional `prover-rs` engine by default when its
build is present. Its honest timings (`41.0 / 80.2 / 78.2 s` prove stage) are not attributed to
either engine and are superseded by the table above; the receipt is kept for its MoE cheat results.

In the [unified dense cheating matrix](../benchmarks/prover/results/c1_unified_qwen3_4b_rtx6000d.json)
(same circuit and engine), three honest proofs took **42.5–49.4 s** in the prove stage (two
`Qwen3-4B` requests and one `Qwen3-0.6B` request).

On the live vLLM HTTP server (`Qwen3-4B`, earlier unified revision, pure-Python prover), 12 honest
API proofs across 10 positive scenario groups took **45.2–51.9 s** each in the prove stage.

### Memory / NI / 4k benchmark: host PSS, one-shot `NI`, `HASH_GRADE_40`, and 4k context

Measured on RTX 6000D on the pre-unification dense circuit
([memory / NI / 4k receipt](../benchmarks/prover/results/c4_batch_ni_longctx_rtx6000d.json)):

| Workload | Prove time | Key measurements (and trade-offs) |
|---|---:|---|
| `Qwen3-4B`, `B = 16` host memory profile | 19.1 s/req | peak **process-tree PSS 24.1 GiB** (the `52.0 GiB` pre-unification dense cheating-matrix and `23.7 GiB` unified three-model figures are RSS on different workloads) |
| `Qwen3-4B`, one-shot `NI` (`B = 8`, 0 second handshake) | 19.0 s/req *(amortized over 151.8 s)* | `1.76 MiB` slice extracted & raw activations freed in `0.06 s` post-commit; **online throughput `5.98` vs. `574.34 tok/s` (`1.04 %` kept)**, max receipt **`704 B`** |
| `HASH_GRADE_40`, `Qwen3-0.6B` (`84 + 84 + 42` draws, `Q = 128`) | 18.5 s | `challenge_mode = 1` with a fixed fixture challenge (not a live client draw); Rust verify `301 ms` |
| `HASH_GRADE_40`, `Qwen3-4B` (`84 + 84 + 42` draws, `Q = 128`, `t_pad = 256`) | **42.4 s** | `challenge_mode = 0` (`NI`); Rust verify `296 ms`. The `≤ 2^-42` per-pool bound is a conditional calculation for independently challenged (`post_commit`) fixed commitments at `σ ≥ 1/2` and does not cover `NI` grinding |
| **`Qwen3-0.6B`** `4k` context (`t_pad = 4096`, 4,090 prompt tokens) | **37.4 s** (after `43.8 s` of trace commitment) | Rust verify `284 ms`, WASM `462 ms`, Python `1.84 s`; 50 % KV eviction rejected |

**Calculated serving-to-proving ratio.** In the live vLLM HTTP benchmark, stock vLLM took
`1.0828 s` for 8 concurrent requests (`0.13535 s` batch-amortized serving time per request). One
live proof's prove stage took `45.2–51.9 s` on the same GPU with the pure-Python prover:
**334–383×** the batch-amortized serving time per request at this batch shape. The ratio compares
the prove stage alone; witness preparation is excluded, and so is any queueing. Python-side
batching in the memory / NI / 4k benchmark achieved only **1.02–1.20×** wall speedup across
`B = 8` and `B = 16` (`1.02–1.03×` on `Qwen3-4B`, `1.15–1.20×` on `Qwen3-0.6B`) because Python
witness assembly and descriptor marshaling dominated. Cutting this ratio with a Rust/CUDA prover
and true multi-request GPU batching is the primary engineering goal of v2.1.

## 3. Verification latency

![Verification time, wire sizes and proving cost](../docs/figures/fig6_verify_and_proof.svg)

Measured in isolated CPU subprocesses (`CUDA_VISIBLE_DEVICES=""`, zero GPU, zero model weights):

| Verifier | Unified three-model, Python prover (`4B`/`20B`/`30B`, 3 proofs) | Unified dense matrix (`Qwen3-4B/0.6B`, 3 proofs) | Unified three-model, earlier run (3 proofs) | Live vLLM HTTP (`Qwen3-4B`, 12 proofs) | Pre-unification dense matrix (`Qwen3-0.6B/4B`, 3 proofs) | Pooled (24 proofs) |
|---|---:|---:|---:|---:|---:|---:|
| Rust `fpn-verify` | **359–366 ms** | 364–367 ms | 363–372 ms | 360–391 ms | 283–286 ms | 283–391 ms |
| WebAssembly (`wasmtime`) | **527–597 ms** | 527–611 ms | 538–596 ms | 523–631 ms | 485–492 ms | 485–631 ms |
| Detached pure-Python reference | **2.46–2.48 s** | 2.46–2.48 s | 2.45–2.48 s | 2.42–2.48 s | 1.78–1.86 s | 1.78–2.48 s |

All 24 honest proofs in the five receipts verify below the 3 s budget. The real `Qwen3-4B` proof
bundled in [`demo/real_llm_bundle/`](../demo/real_llm_bundle) can be checked on any laptop with
`python3 demo/verify_real_llm_bundle.py`; on an Apple M1 it verifies in about 0.2–0.4 s in Rust
and WebAssembly (Node.js) and about 2 s in Python. For the 64-row demonstration bundle in
[`docs/index.html`](../docs/index.html), `node core/wasm/test_demo_bundle.mjs` measures ~10 ms
steady-state (~33 ms first call); open `docs/index.html` locally to time it in your browser.

## 4. Network and static sizes

| Object | Size | Frequency / mode |
|---|---:|---|
| Online receipt (`fpn_receipt`, live HTTP `post_commit`) | 595 B | per reply (`704 B` max in one-shot `NI`) |
| Stateless HTTP response extension (live HTTP) | 631 B | per reply |
| Multi-turn encrypted `state_blob` | 8,192 B (10,924 B base64) | multi-turn only |
| Proof container (`FPN2`) | 8,388,608 B (8 MiB, fixed) | fetched asynchronously |
| Unified circuit descriptor (`desc.bin`, released circuit) | 7,985,467 B (~7.6 MiB) | once per profile; client compiles locally |

## 5. Receipt provenance

| Receipt | Benchmark | Circuit (`circuit_root`) | Snapshot | Proving engine |
|---|---|---|---|---|
| `c3_python_honest_3fam_rtx6000d.json` | unified three-model, honest runs | released unified (`9baa4dc2…`) | recorded | `python` (recorded per model) |
| `c1_unified_qwen3_4b_rtx6000d.json` | unified dense cheating matrix | released unified (`9baa4dc2…`) | recorded | `python` (recorded on honest runs) |
| `c3_unified_multifamily_rtx6000d.json` | unified three-model MoE cheats (honest timings superseded) | released unified (`9baa4dc2…`) | not recorded | not recorded |
| `c2_live_vllm_closed_loop_rtx6000d.json` | live vLLM HTTP | earlier unified (`9d9b07d5…`) | earlier unified snapshot | Python |
| `c1_int4_ffn_detectability_rtx6000d.json` | `int4` FFN detectability analysis | earlier unified revision | earlier unified snapshot | Python |
| `c1_full_model_rtx6000d.json` | pre-unification dense cheating matrix | pre-unification dense (`9ac99547…`) | frozen pre-unification snapshot | Python |
| `c4_batch_ni_longctx_rtx6000d.json` | memory / NI / 4k | pre-unification dense (`63ce2a27…` for `Qwen3-4B` `HASH_GRADE_40`) | frozen pre-unification snapshot | Python |

"Python" without code formatting is inferred from the snapshot dates: those snapshots predate the
optional `prover-rs` engine. [REVIEW.md](../REVIEW.md#4-receipt-provenance) lists the recorded
`git_rev` and command fields. Drivers live in [`benchmarks/prover/`](../benchmarks/prover)
(`bench_c1_*`, `bench_c2_*`, `bench_c3_*`, `bench_c4_*`). The pre-unification dense module has
been removed, so today's `bench_c1_full_model_rtx6000d.py` proves on the released unified circuit
(it produced `c1_unified_qwen3_4b_rtx6000d.json`) and cannot regenerate the pre-unification
receipts.
