# Prover and serving benchmarks (`benchmarks/prover/`)

GPU drivers for the relation-2 (`LLM_INFERENCE_V2`) circuit and the JSON receipts they write. A
receipt is valid only for the snapshot and circuit that produced it.

| Driver | Benchmark | What it measures | Receipt |
|---|---|---|---|
| `bench_c1_full_model_rtx6000d.py` | dense cheating matrix | full-checkpoint commitment reconciled against the safetensors, honest 8 MiB proofs, a 14-case cheating matrix (including a `Qwen3-0.6B` impersonator), Rust / WASM / Python verification | `results/c1_unified_qwen3_4b_rtx6000d.json` (released unified circuit); `results/c1_full_model_rtx6000d.json` (pre-unification circuit) |
| `bench_c2_live_vllm_closed_loop_rtx6000d.py` | live vLLM HTTP | live vLLM with full CUDA graphs: throughput kept with capture and online commitment, receipt and `state_blob` sizes, the HTTP server + prover daemon loop, API cases | `results/c2_live_vllm_closed_loop_rtx6000d.json` |
| `bench_c3_unified_multifamily_rtx6000d.py` | unified three-model | three checkpoints across two model families (`Qwen3-4B` BF16, `gpt-oss-20b` MXFP4, `Qwen3-30B-A3B-FP8`) on one unified circuit: live vLLM capture + online `C_pre`, offline trace root equality, proof + three verifiers against one `circuit_root`, per-model cheats | `results/c3_python_honest_3fam_rtx6000d.json` (honest runs, `--skip-cheats`); `results/c3_unified_multifamily_rtx6000d.json` (earlier run with MoE cheats) |
| `bench_c4_batch_ni_longctx_rtx6000d.py` (+ `c4_host_profile.py`: `prep --env public` / `profile` in separate processes) | memory / NI / 4k | batch proving B = 1 / 8 / 16, one-shot NI, `HASH_GRADE_40`, 4k context, host process-tree PSS | `results/c4_batch_ni_longctx_rtx6000d.json` |

`results/c1_int4_ffn_detectability_rtx6000d.json` is a companion analysis of `int4` FFN
detectability on `Qwen3-4B` under an earlier unified revision (it records one accepted `up_proj`
forgery; its `down_proj` estimate does not model the residual tolerance exactly and is contradicted
by the `down_proj` escape in `c1_unified_qwen3_4b_rtx6000d.json`).

## Which circuit and engine produced each receipt

The checked-in receipts span three generations of the circuit. The drivers in this directory now
prove on the released unified circuit, so they cannot regenerate receipts from earlier generations.

| Receipt | Circuit | `circuit_root` | Snapshot | Proving engine |
|---|---|---|---|---|
| `c3_python_honest_3fam_rtx6000d.json` | released unified circuit | `9baa4dc2…` | recorded | `python` (recorded per model) |
| `c1_unified_qwen3_4b_rtx6000d.json` | released unified circuit | `9baa4dc2…` | recorded | `python` (recorded on honest runs) |
| `c3_unified_multifamily_rtx6000d.json` | released unified circuit | `9baa4dc2…` | not recorded | not recorded |
| `c2_live_vllm_closed_loop_rtx6000d.json` | earlier unified revision | `9d9b07d5…` | earlier unified snapshot | Python |
| `c1_int4_ffn_detectability_rtx6000d.json` | earlier unified revision | (analysis) | earlier unified snapshot | Python |
| `c1_full_model_rtx6000d.json` | pre-unification dense circuit (dense MLP module `llm_v3_mlp`, since removed) | `9ac99547…` | frozen pre-unification snapshot | Python |
| `c4_batch_ni_longctx_rtx6000d.json` | pre-unification dense circuit | `63ce2a27…` (`Qwen3-4B` `HASH_GRADE_40`) and per-profile roots | frozen pre-unification snapshot | Python |

`python` in code formatting is the value the driver recorded: the Python prover in
[`prover/`](../../prover) with its CuPy GPU kernels, not the optional Rust engine. Plain "Python"
is inferred from the snapshot dates: those snapshots predate the optional `prover-rs` engine. The
earlier unified three-model receipt was written before the drivers recorded `prover_engine`, and on
that tree `relation2.prove_relation2_multiphase` selects `prover-rs` by default when its build is
present, so its honest timings are not attributed to either engine; `c3_python_honest_3fam_rtx6000d.json`
supersedes them, and the earlier receipt is kept for its MoE cheat results. The honest-run receipt
was assembled from per-model runs with `--merge-into`, so its `command` field records the last
invocation. The recorded `git_rev` values are local development snapshots, not published commits;
[`REVIEW.md`](../../REVIEW.md#4-receipt-provenance) lists them.

The dense cheating-matrix and unified three-model drivers record `prover_engine`, `witness_s`,
`git_rev`, and the command line. `--save-bundle-dir` exports the honest proof, circuit descriptor,
public inputs, and statement; [`demo/real_llm_bundle/`](../../demo/real_llm_bundle) is one such
`Qwen3-4B` bundle, checked by `python3 demo/verify_real_llm_bundle.py`.

## Measurement notes

- `trace_build_s` (or `trace_commit_s`) rebuilds the execution trace before proving; `witness_s`
  assembles the statement and witness from it; `prove_s` is the prove stage alone.
- Prover VRAM (`prover_vram_peak_gib`, `peak_vram_gib`) is `torch.cuda.max_memory_allocated()`,
  which counts the PyTorch allocator only.
- The `334–383×` cost ratio in the guides compares the live vLLM HTTP prove stage with the
  batch-amortized serving time of 8 concurrent requests; it excludes witness preparation.

`results/vllm_serving_overhead_qwen3_06b.json` is an older RTX 4070 Ti SUPER measurement of the cost of
`fp32` GEMM accumulation (`allow_bf16_reduced_precision_reduction=False`) against stock vLLM on
Qwen3-0.6B; the guide cites it for that one number.

All drivers expect local checkpoint paths and an NVIDIA GPU; verification runs in CPU-only
subprocesses (`CUDA_VISIBLE_DEVICES=""`). Each driver's module docstring lists its options and
environment variables.
