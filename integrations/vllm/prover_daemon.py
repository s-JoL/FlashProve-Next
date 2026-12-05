#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Asynchronous `FPN2 Relation 2 v2` GPU Prover Daemon (`v3.0`).

  python3 integrations/vllm/prover_daemon.py --model PATH/TO/Qwen3-0.6B --store STORE_DIR --spool SPOOL

For every job queued by `integrations/vllm/fpn_vllm_server.py`:
  1. Atomically claims `pending/<id>.job` -> `working/<owner>/<id>.job`.
  2. Extracts the welded `FullInferenceWitness` (`extract_welded_witness`) and proves an `8 MiB`
     `FPN2 Relation 2 v2` (`Q = 128`, `DESC_VERSION_V2 = 2`) proof on GPU (`CE.CudaEngine()`).
  3. Runs an isolated CPU-only (`CUDA_VISIBLE_DEVICES=""`) self-check via zero-dependency Rust
     `core/target/release/fpn-verify` against `(circuit_root, stmt_digest, pub.bin, desc.bin)`.
  4. Publishes `ready/<id>.proof` + `ready/<id>.json` ONLY on exit code 0 + `"VERIFIED"`;
     otherwise records `failed/<id>.json` (`HTTP 409 withheld`).
"""
from __future__ import annotations

import argparse
from collections import OrderedDict
import gc
import hashlib
import json
import os
import pickle
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (HERE, ROOT, ROOT / "prover", ROOT / "serve", ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_serve.capture.ports import CaptureLayout, CaptureOptions, CaptureTier, ModelDims  # noqa: E402
from prover.fpn_prover.backend import batch_prover as BP  # noqa: E402
from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.backend import field_gpu as FG  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402
from prover.fpn_prover.runtime import json_dfa as JD  # noqa: E402
from prover.fpn_prover.runtime import ni_compact_slice as NCS  # noqa: E402
from prover.fpn_prover.runtime import pagestore_bridge as PSB  # noqa: E402
from prover.fpn_prover.runtime import streaming_witness as SW  # noqa: E402
from prover.fpn_prover.runtime import unified_weights as UW  # noqa: E402
from spool import Spool  # noqa: E402

STOP = {"n": 0}


def _sig(_signum, _frame):
    STOP["n"] += 1
    if STOP["n"] > 1:
        os._exit(130)


def isolated_cpu_rust_self_check(
    rust_bin: Path,
    art,
    stmt: FTC.FullInferenceStatement,
    *,
    expected_desc: bytes,
    expected_circuit_root: bytes,
    timeout: float = 120.0,
) -> tuple[bool, str, float]:
    """Run zero-dependency Rust `fpn-verify` in an isolated CPU-only (`CUDA_VISIBLE_DEVICES=""`) subprocess
    against the envelope-pinned static `(expected_desc, expected_circuit_root)`."""
    if art.desc != expected_desc or art.circuit_root != expected_circuit_root:
        return False, "REJECTED: E_DESC_MISMATCH", 0.0
    env_clean = {k: v for k, v in os.environ.items() if not k.startswith("PYTHON")}
    env_clean["CUDA_VISIBLE_DEVICES"] = ""
    raw_pub = stmt.public_inputs_bytes()
    s_dig = stmt.digest()
    with tempfile.TemporaryDirectory(prefix="fpn_daemon_chk_") as td:
        td_p = Path(td)
        p_prf = td_p / "proof.fpn2"
        p_dsc = td_p / "desc.bin"
        p_pub = td_p / "pub.bin"
        p_prf.write_bytes(art.container)
        p_dsc.write_bytes(expected_desc)
        p_pub.write_bytes(raw_pub)
        t0 = time.perf_counter()
        proc = subprocess.run(
            [
                str(rust_bin), str(p_prf),
                "--circuit-desc", str(p_dsc),
                "--public-inputs", str(p_pub),
                "--circuit-root", expected_circuit_root.hex(),
                "--stmt-digest", s_dig.hex(),
            ],
            capture_output=True,
            text=True,
            env=env_clean,
            timeout=timeout,
        )
        dt_ms = (time.perf_counter() - t0) * 1000.0
        out = (proc.stdout.strip() or proc.stderr.strip()).splitlines()[-1] if (proc.stdout.strip() or proc.stderr.strip()) else "EMPTY"
        return (proc.returncode == 0 and out == "VERIFIED"), out, round(dt_ms, 2)


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--spool", required=True)
    ap.add_argument("--rust-bin", type=Path, default=ROOT / "core" / "target" / "release" / "fpn-verify")
    ap.add_argument("--poll", type=float, default=0.25)
    ap.add_argument("--exit-when-idle", type=float, default=0.0)
    ap.add_argument("--queries", type=int, default=128)
    # Default B = 1: the solo prover's VRAM policy is what lets the unified P256 circuit (peak ~72 GiB on an empty
    # 84 GB card) run next to a co-resident vLLM; lock-step widths B >= 2 need a card with that much headroom per
    # request (true B = 8-16 batching is the v2.1 `prover-rs` deliverable).
    ap.add_argument("--batch-size", type=int, default=1, help="Max lock-step vectorized GPU batch width B")
    args = ap.parse_args()

    signal.signal(signal.SIGINT, _sig)
    signal.signal(signal.SIGTERM, _sig)

    store_dir = Path(args.store)
    os.chmod(store_dir, 0o700)
    mmap_dir = store_dir / "model_commitment_mmap_v3"
    mc_pkl = store_dir / "model_commitment_v3.pkl"
    if (mmap_dir / "meta.json").exists():
        model_com = SW.MmapModelCommitmentStore.open_readonly(mmap_dir)
        mc_src = "mmap"
    elif mc_pkl.exists():
        os.chmod(mc_pkl, 0o600)
        with open(mc_pkl, "rb") as f:
            model_com = pickle.load(f)
        mc_src = "pickle"
    else:
        raise FileNotFoundError(f"Missing {mmap_dir} and {mc_pkl} (start fpn_vllm_server.py first to initialize store)")

    tok = AutoTokenizer.from_pretrained(args.model)
    token_bytes = JD.token_bytes_from_hf_tokenizer(tok)

    B_gpu = FG.GpuBackend() if torch.cuda.is_available() else None
    eng = CE.CudaEngine() if torch.cuda.is_available() else CE.HostEngine()
    # exact native checkpoint decode (bit-identical bf16 to the server's vLLM-resident weights for bf16 checkpoints)
    proj = UW.NativeCheckpointWeights(args.model, device="cuda" if torch.cuda.is_available() else "cpu")
    g_m = model_com.geom
    cap_layout = CaptureLayout.build(
        ModelDims(
            n_layers=g_m.n_layers, d_model=g_m.d_model,
            n_q_heads=g_m.n_q_heads, n_kv_heads=g_m.n_kv_heads,
            head_dim=g_m.head_dim, d_ff=int(model_com.layer_meta[0]["d_ffs"]), name=Path(args.model).name,
        ),
        CaptureOptions(tier=CaptureTier.FULL_NO_KV, capture_norm_outputs=False, capture_act=True),
    )

    spool = Spool(args.spool)
    owner = spool.attach_worker()
    spool.requeue_stale()
    print(
        f"[daemon-v3] attached owner={owner} | store={mc_src} | batch_max={args.batch_size} | model_id={model_com.model_id_bytes.hex()[:16]}..",
        flush=True,
    )

    MAX_DAEMON_DFA_CACHE = 2
    dfa_cache: OrderedDict[str, tuple] = OrderedDict()
    batch_provers: dict[tuple, BP.BatchProver] = {}
    idle_since = time.time()

    def _prepare_one_witness(job: dict) -> tuple[FTC.FullInferenceEnvelope, FTC.FullInferenceStatement, FW.FullInferenceWitness, float]:
        t_w0 = time.perf_counter()
        env: FTC.FullInferenceEnvelope = job["env"]
        stmt: FTC.FullInferenceStatement = job["stmt"]
        pre_wit = NCS.job_witness_or_none(job, model_com)
        if pre_wit is not None:
            return env, stmt, pre_wit, time.perf_counter() - t_w0
        if "trace_com" in job:
            trace_com: FTC.FullTraceCommitment = job["trace_com"]
        else:
            trace_com = PSB.build_unified_trace_from_pagestore(
                job["raw_u16_mat"], job.get("layout") or cap_layout, env, model_com, proj,
                n_prompt=int(job["n_prompt"]),
                gen_tokens=list(job["all_gen_tokens"]),
                salt_seed=bytes(job["salt_seed"]),
                root_only=False,
                B=B_gpu,
            )
            if trace_com.trace_root != stmt.trace_root:
                raise RuntimeError("reconstructed FullTraceCommitment root != stmt.trace_root")

        cot_tokens: list[int] = list(job["cot_tokens"])
        schema_obj = job.get("schema")
        schema_pfx: bytes = bytes(job.get("schema_prefix_bytes", b""))
        schema_sfx: bytes = bytes(job.get("schema_suffix_bytes", b""))
        if schema_obj is not None:
            q_cap = (1 << env.dfa_state_bits) - 1
            sdfa = JD.compile_json_schema_dfa(
                schema_obj, prefix_bytes=schema_pfx, suffix_bytes=schema_sfx, q_max=q_cap,
            )
            skey = (
                f"{sdfa.n_states}:"
                + hashlib.sha256(sdfa.trans.tobytes() + json.dumps(sorted(sdfa.accept)).encode("ascii")).hexdigest()
                + f"|{env.dfa_tree_depth}|{env.dfa_state_bits}"
            )
            if skey in dfa_cache:
                dfa_cache.move_to_end(skey)
            else:
                while len(dfa_cache) >= MAX_DAEMON_DFA_CACHE:
                    dfa_cache.popitem(last=False)
                gc.collect()
                dtree, next_q, _, acc_after = JD.build_schema_dfa_merkle_tree(
                    env, sdfa, token_bytes, B=B_gpu,
                )
                dfa_cache[skey] = (dtree, next_q, acc_after)
            dfa_tree, dfa_next_q, dfa_acc_after = dfa_cache[skey]
        else:
            dfa_tree = None
            dfa_next_q = None
            dfa_acc_after = None

        wit = FW.extract_welded_witness(
            env, stmt, model_com, trace_com, dfa_tree,
            cot_tokens=cot_tokens,
            hist_tokens=list(job.get("hist_tokens", [])),
            stop_tokens=list(job.get("stop_tokens", [])),
            prev_st_words=job.get("prev_st_words"),
            next_st_words=job.get("next_st_words"),
            dfa_next_q=dfa_next_q,
            dfa_accept_after=dfa_acc_after,
            B=B_gpu,
        )
        return env, stmt, wit, time.perf_counter() - t_w0

    try:
        while STOP["n"] == 0:
            first = spool.claim_next()
            if first is None:
                if args.exit_when_idle > 0 and (time.time() - idle_since) >= args.exit_when_idle:
                    print("[daemon-v3] idle timeout reached, exiting cleanly.", flush=True)
                    break
                time.sleep(args.poll)
                continue

            idle_since = time.time()
            claimed_batch = [first]
            max_b = max(1, int(args.batch_size))
            while len(claimed_batch) < max_b:
                nxt = spool.claim_next()
                if nxt is None:
                    break
                claimed_batch.append(nxt)

            prepared_by_env: dict[tuple, list[tuple[str, FTC.FullInferenceStatement, FW.FullInferenceWitness, float]]] = {}
            for pid, job in claimed_batch:
                try:
                    env, stmt, wit, t_wit = _prepare_one_witness(job)
                    prepared_by_env.setdefault((env, int(args.queries)), []).append((pid, stmt, wit, t_wit))
                except Exception as exc:
                    spool.finish_failed(pid, f"{type(exc).__name__}: {exc}")
                    print(f"[daemon-v3] FAILED witness pid={pid[:12]}..: {type(exc).__name__}: {exc}", flush=True)
            del claimed_batch
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            if hasattr(eng, "cp"):
                eng.cp.get_default_memory_pool().free_all_blocks()

            for env_key, grp_items in prepared_by_env.items():
                env_g, q_g = env_key
                try:
                    if env_key not in batch_provers:
                        batch_provers[env_key] = BP.BatchProver(
                            env_g, engine=eng, queries=q_g, max_batch=max_b,
                        )
                    bprover = batch_provers[env_key]
                    t_p0 = time.perf_counter()
                    arts = bprover.prove_batch([(st_i, wt_i) for (_, st_i, wt_i, _) in grp_items])
                    t_batch_prove = time.perf_counter() - t_p0
                    amortized_prove_s = t_batch_prove / max(1, len(grp_items))
                except Exception as exc:
                    gc.collect()
                    if torch.cuda.is_available():
                        torch.cuda.empty_cache()
                    if hasattr(eng, "cp"):
                        eng.cp.get_default_memory_pool().free_all_blocks()
                    for pid_f, _, _, _ in grp_items:
                        spool.finish_failed(pid_f, f"{type(exc).__name__}: {exc}")
                        print(f"[daemon-v3] FAILED batch pid={pid_f[:12]}..: {type(exc).__name__}: {exc}", flush=True)
                    continue

                exp_desc, exp_root = bprover.expected_desc, bprover.expected_circuit_root
                for (pid, stmt, _wit, t_wit), art in zip(grp_items, arts):
                    ok_chk, chk_msg, chk_ms = isolated_cpu_rust_self_check(
                        args.rust_bin, art, stmt, expected_desc=exp_desc, expected_circuit_root=exp_root,
                    )
                    if not ok_chk:
                        spool.finish_failed(pid, f"self-check failed: {chk_msg}")
                        print(f"[daemon-v3] REJECTED self-check pid={pid[:12]}..: {chk_msg}", flush=True)
                        continue
                    desc_path = store_dir / f"desc_{art.circuit_root.hex()[:16]}.bin"
                    if not desc_path.exists():
                        desc_path.write_bytes(art.desc)
                    spool.finish_ready(pid, art.container, {
                        "circuit_root_hex": art.circuit_root.hex(),
                        "stmt_digest_hex": stmt.digest().hex(),
                        "pub_inputs_hex": stmt.public_inputs_bytes().hex(),
                        "desc_file": str(desc_path.name),
                        "batch_width": len(grp_items),
                        "batch_wall_prove_s": round(t_batch_prove, 3),
                        "witness_s": round(t_wit, 3),
                        "prove_s": round(amortized_prove_s, 3),
                        "self_check_ms": chk_ms,
                        "proof_bytes": len(art.container),
                    })
                    print(
                        f"[daemon-v3] VERIFIED pid={pid[:12]}.. | B={len(grp_items)} | prove_amortized={amortized_prove_s:.2f}s (wall={t_batch_prove:.2f}s) | rust_chk={chk_ms:.1f}ms",
                        flush=True,
                    )
                del arts
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                if hasattr(eng, "cp"):
                    eng.cp.get_default_memory_pool().free_all_blocks()
            del prepared_by_env
    finally:
        spool.detach_worker()


if __name__ == "__main__":
    main()
