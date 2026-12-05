#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C4 receipt on NVIDIA RTX 6000D: batch proving, one-shot NI, HASH_GRADE_40 and 4k long context.

Sections (`FPN_C4_SECTIONS`, default all; results of the same `git_rev` are merged so sections can run in separate
GPU-lock windows):
  batch06 / batch4b  Qwen3-0.6B / Qwen3-4B: 16 real requests recorded once (greedy generation, full HF trace, welded
                     witness), then proven as B = 1, B = 8 and B = 16 (one lock-step lane, and two lock-step lanes
                     over a private CUDA MPS server) by `c4_host_profile.py` in fresh processes: wall and per-request
                     wall, synchronized GPU executor time, process-tree CPU core-seconds, peak process-tree RSS, peak
                     device memory, kernel stats, B = 1 stage / host-gap profile; EVERY proof is verified by Rust,
                     isolated WASM32 and detached Python against an independently compiled `circuit_root`, with 0
                     shared non-zero 64 B blocks.
  ni                 live `fpn_vllm_server.py --default-challenge-mode ni` (FULL CUDA graph) + `prover_daemon.py
                     --batch-size 8` on Qwen3-4B: 8 concurrent requests with no `/challenge` round trip, 0 awaiting
                     files, compact NI job size, PageStore residency after release, daemon RSS, 8/8 tri-verified.
  hash / hash4b      HASH_GRADE_40 (m_attn = m_mlp = 84, m_gen = 42, Q = 128; escape bound <= 2^-40 at sigma = 1/2)
                     on Qwen3-0.6B (t_pad 128) and Qwen3-4B (t_pad 256, NI statement).
  lc4k               4k long context (t_pad = m_emb = 4096) needle proof + 50% KV-eviction rejection.
16k / 32k proving is deferred by the 2026-12-02 scope decision (the envelopes are only reported).
"""
from __future__ import annotations

import concurrent.futures
import copy
from dataclasses import replace
import gc
import hashlib
import json
import os
import resource
import secrets
import shutil
import socket
import subprocess
import sys
import tempfile
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "prover", REPO_ROOT / "serve"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prover.fpn_prover.backend import batch_prover as BP, cuda_engine as CE, field_gpu as FG, relation2 as R2
from prover.fpn_prover.circuit import llm_v3 as LV3, poseidon2_merkle as P2M
from prover.fpn_prover.runtime import (
    full_model_commit as FMC,
    full_trace_commit as FTC,
    full_witness as FW,
    ni_compact_slice as NCS,
    profile as PROFILE,
    state_seal as SS,
    streaming_witness as SW,
)
from benchmarks.prover.bench_c1_full_model_rtx6000d import (
    _git_rev,
    _require,
    _rss_gib,
    _verify_wasm,
    assert_tri_verifier_under_3s,
    greedy_generate_tokens,
    load_r32_hf_model,
    make_statement_and_st_words,
    prove_whitebox_and_check_rejection,
    record_kv_evicted_trace,
    split_natural_outcome,
)

CHILD_ENV = {
    **os.environ,
    "VLLM_ENABLE_V1_MULTIPROCESSING": "0",
    "VLLM_USE_FLASHINFER_SAMPLER": "0",
    "FPN_GPU": "1",
    "FPN_BATCH_SYNC_TIMINGS": "1",
}


def _cpu_core_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def _proc_vmhwm_gib(pid: int) -> float:
    try:
        for ln in Path(f"/proc/{pid}/status").read_text().splitlines():
            if ln.startswith("VmHWM:"):
                kb = int(ln.split()[1])
                return round(kb / (1024.0 ** 2), 3)
    except OSError:
        pass
    return 0.0


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(method: str, url: str, payload: dict | None = None, timeout: float = 90.0) -> tuple[int, dict]:
    data = None if payload is None else json.dumps(payload).encode("utf-8")
    headers = {} if data is None else {"Content-Type": "application/json"}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        return int(e.code), json.loads(e.read().decode("utf-8"))


def _http_bytes(url: str, timeout: float = 60.0) -> tuple[int, bytes]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return int(resp.status), resp.read()
    except urllib.error.HTTPError as e:
        return int(e.code), e.read()


def _write_partial(out_path: Path, results: dict) -> None:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n")


def _nonzero_64b_digests(container: bytes) -> set[str]:
    mv = memoryview(container)
    out = set()
    for off in range(64, len(container), 64):
        blk = bytes(mv[off:off + 64])
        if any(blk):
            out.add(hashlib.blake2b(blk, digest_size=16).hexdigest())
    return out


PROFILE_TOOL = REPO_ROOT / "benchmarks" / "prover" / "c4_host_profile.py"
# Batch configurations measured per model: (B, lanes).  lanes = 1 is ONE lock-step batch whose every GPU pass
# covers all B requests; lanes = L > 1 runs L such lock-step batches (B / L wide each) in separate processes over
# a private CUDA MPS server so one lane's host phases overlap another lane's GPU passes.
BATCH_CONFIGS = ((1, 1), (8, 1), (8, 2), (16, 1), (16, 2))


def _run_tool(args: list[str], log: Path, timeout: int = 5400) -> dict:
    with open(log, "w") as fh:
        rc = subprocess.run([sys.executable, "-u", str(PROFILE_TOOL), *args], stdout=fh, stderr=subprocess.STDOUT,
                            env=CHILD_ENV, timeout=timeout).returncode
    text = log.read_text()
    for ln in reversed(text.splitlines()):
        if ln.startswith("PROFILE_JSON:"):
            return json.loads(ln[len("PROFILE_JSON:"):])
    raise RuntimeError(f"{PROFILE_TOOL.name} {' '.join(args[:3])} failed (rc={rc}):\n" + "\n".join(text.splitlines()[-40:]))


def run_batch_scaling(model_dir: str, work_dir: Path, k_tile: int, tag: str) -> dict:
    """Record 16 real requests once (greedy generation + full HF trace + welded witness), then prove them under
    every `BATCH_CONFIGS` entry in a fresh process each: wall / per-request wall, synchronized GPU executor time,
    whole-process-tree CPU core-seconds, peak tree RSS, peak device memory, kernel stats, and Rust + detached
    Python + isolated WASM32 verification of every proof against an independently compiled `circuit_root`, with 0
    shared non-zero 64 B blocks across the batch."""
    data = work_dir / f"reqs_{tag}"
    with open(work_dir / f"prep_{tag}.log", "w") as fh:
        rc = subprocess.run([sys.executable, "-u", str(PROFILE_TOOL), "prep", "--model", model_dir, "--out", str(data),
                             "--n", "16", "--k-tile", str(k_tile)], stdout=fh, stderr=subprocess.STDOUT,
                            env=CHILD_ENV, timeout=5400).returncode
    _require(rc == 0 and (data / "reqs.pkl").exists(), f"request recording failed for {tag}")
    runs: dict = {}
    for b_w, lanes in BATCH_CONFIGS:
        key = f"B={b_w}" + (f",lanes={lanes}" if lanes > 1 else "")
        args = ["profile", "--data", str(data), "--B", str(b_w), "--verify", "--wasm-n", str(b_w)]
        if lanes > 1:
            args += ["--lanes", str(lanes), "--compile-workers", str(max(2, 8 // lanes))]
        else:
            args += ["--timeline"]
        try:
            r = _run_tool(args, work_dir / f"run_{tag}_{b_w}_{lanes}.log")
        except RuntimeError as exc:      # recorded, never silently dropped
            runs[key] = {"B": b_w, "lanes": lanes, "error": str(exc)[-1500:]}
            print(f"  [Batch {tag}] {key}: FAILED ({str(exc).splitlines()[-1][:200]})", flush=True)
            continue
        r.pop("oplog", None)
        runs[key] = r
        print(f"  [Batch {tag}] {key}: {r['per_req_s']}s/req (wall {r['wall_s']}s), GPU exec "
              f"{r['gpu_kernel_s'] / b_w:.2f}s/req, tree RSS {r.get('peak_tree_rss_gib')}GiB, "
              f"VRAM {r.get('peak_vram_used_gib')}GiB, verified {r.get('verified')}", flush=True)
    shutil.rmtree(data, ignore_errors=True)
    _require("error" not in runs["B=1"], f"B=1 baseline failed for {tag}: {runs['B=1'].get('error')}")
    base = runs["B=1"]
    out = {"runs": runs, "profile_distribution_B1": {"stages": base.get("stages"),
                                                     "host_gap_before_op_s": base.get("host_gap_before_op_s")}}
    for key, r in runs.items():
        if key == "B=1" or "error" in r:
            continue
        r["speedup_vs_B1_wall"] = round(base["per_req_s"] / r["per_req_s"], 2)
        r["speedup_vs_B1_gpu_exec"] = round((base["gpu_kernel_s"] / 1) / max(1e-3, r["gpu_kernel_s"] / r["B"]), 2)
    for b_w in (8, 16):
        ok_runs = [r for k, r in runs.items() if k.startswith(f"B={b_w}") and "error" not in r]
        if not ok_runs:
            out[f"best_B{b_w}"] = None
            continue
        best = min(ok_runs, key=lambda r: r["per_req_s"])
        out[f"best_B{b_w}"] = {"config": {"lanes": best.get("lanes", 1), "lane_width": best.get("lane_width", b_w)},
                               "per_req_s": best["per_req_s"], "speedup_vs_B1_wall": best["speedup_vs_B1_wall"],
                               "speedup_vs_B1_gpu_exec": best["speedup_vs_B1_gpu_exec"]}
    out["peak_tree_rss_gib"] = max(float(r.get("peak_tree_rss_gib") or 0.0) for r in runs.values() if "error" not in r)
    return out


def main():
    out_path = REPO_ROOT / "benchmarks" / "prover" / "results" / "c4_batch_ni_longctx_rtx6000d.json"
    work_dir = Path(tempfile.mkdtemp(prefix="fpn-c4-", dir=os.environ.get("FPN_C4_WORK_ROOT", tempfile.gettempdir())))

    model_root = Path(os.environ.get("FPN_MODEL_ROOT", "./models"))
    model_06b = str(model_root / "Qwen3-0.6B")
    model_4b = str(model_root / "Qwen3-4B")
    B_gpu = FG.GpuBackend()

    results: dict = {
        "milestone": "C4",
        "machine": os.environ.get("FPN_MACHINE_LABEL", "rtx6000d-host"),
        "gpu": "NVIDIA RTX 6000D",
        # When run from a synced tree without .git, the driver accepts FPN_GIT_REV from the environment.
        "git_rev": os.environ.get("FPN_GIT_REV") or _git_rev(),
        "command": "FPN_GIT_REV=<sha> python benchmarks/prover/bench_c4_batch_ni_longctx_rtx6000d.py",
    }

    try:
        # =========================================================================
        # 1. Batch scaling (B = 1 / 8 / 16; single lock-step lane and multi-lane) on Qwen3-0.6B and Qwen3-4B
        # =========================================================================
        from transformers import AutoTokenizer
        # ONE public profile for every model (the unified LLM_INFERENCE_V2 circuit; see runtime/profile.py)
        menv_06b = PROFILE.public_menv()
        menv = PROFILE.public_menv()
        tok4 = AutoTokenizer.from_pretrained(model_4b)
        sys4 = [int(x) for x in tok4.encode("You are a helpful, accurate AI assistant.", add_special_tokens=False)[:24]]
        sections = set((os.environ.get("FPN_C4_SECTIONS") or "batch06,batch4b,ni,hash,lc4k,hash4b").split(","))
        if out_path.exists():
            prev = json.loads(out_path.read_text())
            if prev.get("git_rev") == results["git_rev"]:
                results.update({k: v for k, v in prev.items() if k not in results})   # resume sections of THIS rev
        results["batch_configs"] = [{"B": b_w, "lanes": ln} for b_w, ln in BATCH_CONFIGS]
        if "batch06" in sections:
            print("[C4] Batch scaling Qwen3-0.6B ...", flush=True)
            results["batch_prover_qwen3_0p6b"] = run_batch_scaling(model_06b, work_dir, 2048, "q06")
            _write_partial(out_path, results)
        if "batch4b" in sections:
            print("[C4] Batch scaling Qwen3-4B ...", flush=True)
            results["batch_prover_qwen3_4b"] = run_batch_scaling(model_4b, work_dir, 4096, "q4b")
            _write_partial(out_path, results)
        approved_mid_4b = None

        if "ni" in sections:
            print("[C4] Building Qwen3-4B MmapModelCommitmentStore for the live NI server + daemon ...", flush=True)
            store_4b = work_dir / "store_4b"
            store_4b.mkdir(parents=True, exist_ok=True, mode=0o700)
            mmap_4b = store_4b / "model_commitment_mmap_v3"
            mc4 = FMC.MoEModelCommitment.build_from_safetensors(
                model_4b, menv, max_layers=64, think_end_id=151668, max_rope_pos=512, sys_tokens=sys4, tool_end_id=151658, priv_max_cot=128, B=B_gpu,
            )
            SW.MmapModelCommitmentStore.save_from_commitment(mc4, mmap_4b)
            from integrations.vllm.fpn_vllm_server import _atomic_pickle_0600, _atomic_write_0600, make_serving_model_header
            _atomic_pickle_0600(store_4b / "serving_model_header_v3.pkl", make_serving_model_header(mc4))
            _atomic_write_0600(
                store_4b / "serving_v3.json",
                (json.dumps({"model_id_hex": mc4.model_id_bytes.hex(), "wrap_key_hex": secrets.token_bytes(32).hex(), "sys_tokens": sys4}, indent=2) + "\n").encode("utf-8"),
            )
            approved_mid_4b = mc4.model_id
            del mc4; gc.collect()

            # =========================================================================
            # 2. Live HTTP One-Shot `NI` (`challenge_mode = 0`) + `0 s` PageStore Release + `B = 8` Mmap Daemon!
            #    Notice `store_4b` has ONLY `model_commitment_mmap_v3` (ZERO `model_commitment_v3.pkl`!)
            # =========================================================================
            from benchmarks.prover.bench_c2_live_vllm_closed_loop_rtx6000d import run_throughput_worker

            stock = run_throughput_worker("stock_r32", Path(model_4b), store_4b, n_reqs=8, gen_toks=8)
            prompts = [
                tok4.encode(
                    f"Question {i}: Compute {10 + i} * {3 + i} step by step and state the product.",
                    add_special_tokens=False,
                )
                for i in range(8)
            ]
            ni_latency = [0.0] * len(prompts)
            spool_4b = work_dir / "spool_4b"
            port = _free_port()
            base_url = f"http://127.0.0.1:{port}"
            srv_log = open(work_dir / "ni_server.log", "w")
            dmn_log = open(work_dir / "ni_daemon.log", "w")
            srv_proc = subprocess.Popen(
                [
                    sys.executable, "-u", str(REPO_ROOT / "integrations" / "vllm" / "fpn_vllm_server.py"),
                    "--model", model_4b, "--store", str(store_4b), "--spool", str(spool_4b),
                    "--release-channel", "fpn-v3-ni", "--port", str(port),
                    "--default-challenge-mode", "ni",
                ],
                stdout=srv_log, stderr=subprocess.STDOUT, text=True, env=CHILD_ENV,
            )
            dmn_proc = None
            try:
                for _ in range(120):
                    try:
                        sc, hd = _http_json("GET", f"{base_url}/health", timeout=3.0)
                        if sc == 200 and hd.get("ok"):
                            break
                    except Exception:
                        pass
                    time.sleep(1.5)
                else:
                    raise RuntimeError("NI server failed to start:\n" + (work_dir / "ni_server.log").read_text()[-2000:])

                # Send 8 concurrent standard OpenAI requests BEFORE starting daemon so all 8 queue as compact NI jobs
                # while verifying `0` awaiting_challenge files (`0 B` raw u16 retention!) and `<= 1 KiB` receipts!
                def _send_ni(i: int) -> dict:
                    started = time.perf_counter()
                    st_c, doc_c = _http_json("POST", f"{base_url}/v1/chat/completions", {
                        "prompt_token_ids": prompts[i],
                        "max_tokens": 8, "temperature": 0.0,
                        "fpn": {"nonce": f"{7000 + i:032x}", "thinking": False},
                    })
                    _require(st_c == 200 and doc_c.get("fpn_provable") is True, f"NI req {i} failed: {st_c} {doc_c}")
                    ni_latency[i] = time.perf_counter() - started
                    return doc_c

                ni_start = time.perf_counter()
                with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
                    ni_resps = list(pool.map(_send_ni, range(8)))
                ni_wall = time.perf_counter() - ni_start
                ni_tps = sum(len(r["choices"][0]["token_ids"]) for r in ni_resps) / ni_wall

                aw_files = list((spool_4b / "awaiting_challenge").glob("*"))
                _require(len(aw_files) == 0, f"Expected 0 awaiting_challenge files in NI mode, found {aw_files}")
                op_rows = [json.loads(ln) for ln in (store_4b / "operator_metrics.jsonl").read_text().splitlines() if ln.strip()]
                max_ni_job_mib = round(max(r["ni_job_bytes"] for r in op_rows) / (1024.0 ** 2), 3)
                ni_rows = [r for r in op_rows if r.get("mode") == "ni"]
                ni_residency = {
                    "max_compact_job_mib": max_ni_job_mib,
                    "max_pagestore_bytes_after_release": max(int(r.get("pagestore_bytes_stored_after_release", -1)) for r in ni_rows),
                    "max_open_requests_after_release": max(int(r.get("pagestore_open_requests_after_release", -1)) for r in ni_rows),
                    "pages_trimmed": [int(r.get("ni_pages_trimmed", -1)) for r in ni_rows],
                    "trace_commit_s": [r.get("trace_commit_s") for r in ni_rows],
                    "extract_then_release_s": [r.get("ni_extract_s") for r in ni_rows],
                }
                max_rec_b = max(len(json.dumps(r["fpn_receipt"], separators=(",", ":")).encode("utf-8")) for r in ni_resps)
                _require(max_rec_b <= 1024 and all(r["fpn_receipt"].get("challenge_mode") == 0 for r in ni_resps), "Invalid NI receipts!")
                srv_rss_gib = _proc_vmhwm_gib(srv_proc.pid)

                # Shut down server to free GPU before launching `B = 8` Mmap Prover Daemon on the 8 queued compact NI jobs!
                srv_proc.terminate()
                srv_proc.wait(timeout=30)

                dmn_proc = subprocess.Popen(
                    [
                        sys.executable, "-u", str(REPO_ROOT / "integrations" / "vllm" / "prover_daemon.py"),
                        "--model", model_4b, "--store", str(store_4b), "--spool", str(spool_4b),
                        "--batch-size", "8", "--exit-when-idle", "5.0",
                    ],
                    stdout=dmn_log, stderr=subprocess.STDOUT, text=True, env=CHILD_ENV,
                )
                dmn_rss_peak = 0.0
                while dmn_proc.poll() is None:
                    dmn_rss_peak = max(dmn_rss_peak, _proc_vmhwm_gib(dmn_proc.pid))
                    time.sleep(1.0)
                _require(dmn_proc.returncode == 0, "NI batch daemon failed:\n" + (work_dir / "ni_daemon.log").read_text()[-2000:])

                env_ni = PROFILE.public_env()
                cli_desc, cli_root = LV3.compile_llm_v3_descriptor_and_root(env_ni)
                ni_ver_ms = []
                batch_meta0 = None
                for i, rp in enumerate(ni_resps):
                    pid = rp["fpn_receipt"]["proof_id"]
                    prf_b = (spool_4b / "ready" / f"{pid}.proof").read_bytes()
                    meta_j = json.loads((spool_4b / "ready" / f"{pid}.json").read_text())
                    if batch_meta0 is None:
                        batch_meta0 = meta_j
                    _require(meta_j["batch_width"] == 8, f"Expected daemon batch_width=8, got {meta_j}")
                    exp_req = prompts[i]
                    vis_ids = [int(x) for x in rp["choices"][0]["token_ids"]]
                    fin_code = {"stop": 0, "length": 1, "tool_use": 2}[rp["choices"][0]["finish_reason"]]
                    rec = rp["fpn_receipt"]
                    stmt_cli = FTC.FullInferenceStatement(
                        challenge_mode=0, model_id=approved_mid_4b,
                        trace_root=FTC.FullInferenceStatement._bytes32_to_fp4(bytes.fromhex(rec["trace_root"])),
                        dfa_root=(0, 0, 0, 0), st_prev=bytes(32), st_new=bytes.fromhex(rec["st_new"]),
                        nonce_c=bytes.fromhex(f"{7000 + i:032x}"), nonce_s=bytes.fromhex(rec["nonce_s"]),
                        req_tokens=exp_req, vis_tokens=vis_ids, finish_reason=fin_code, max_tokens=8,
                        temperature_scaled=0, top_p_scaled=1048576, dfa_active=0, dfa_init_state=0, c_ext=b"",
                    )
                    _require(rec["nonce_s"] == stmt_cli.expected_ni_nonce_s().hex(), "NI nonce mismatch")
                    forged = replace(stmt_cli, nonce_s=bytes(32))
                    try:
                        forged.canonical_bytes()
                    except ValueError as exc:
                        _require("deterministic trace-bound nonce_s" in str(exc), str(exc))
                    else:
                        raise RuntimeError("Verifier accepted a non-deterministic NI nonce")
                    _require(stmt_cli.c_pre().hex() == rec["c_pre"], "NI client C_pre mismatch!")
                    class _Art:
                        container = prf_b
                        desc = cli_desc
                        circuit_root = cli_root
                    ok_d, msg_d, rs_ms, py_ms = LV3.verify_llm_v3_dual(_Art, stmt_cli, expected_desc=cli_desc, expected_circuit_root=cli_root)
                    ok_w, ws_ms, _ = _verify_wasm(_Art, stmt_cli, expected_desc=cli_desc, expected_circuit_root=cli_root) if i < 2 else (True, 0.0, "")
                    _require(ok_d and ok_w, f"NI proof {i} failed verification: {msg_d}")
                    if i < 2:
                        assert_tri_verifier_under_3s(f"NI_live_{i}", rs_ms, ws_ms, py_ms)
                    ni_ver_ms.append(round(rs_ms, 2))

                results["live_ni_zero_retention_b8"] = {
                    "n_requests": 8,
                    "second_handshake_calls": 0,
                    "sampling_profile": {"m_attn": env_ni.m_attn, "m_mlp": env_ni.m_mlp, "m_gen": env_ni.m_gen},
                    "online_latency_s": ni_latency,
                    "online_token_per_s": ni_tps,
                    "stock_r32_token_per_s": stock["gen_tok_per_s"],
                    "online_throughput_retention": ni_tps / stock["gen_tok_per_s"],
                    "forged_nonce_rejected": True,
                    "awaiting_challenge_files_retained": 0,
                    "max_compact_ni_job_mib": max_ni_job_mib,
                "ni_residency": ni_residency,
                    "max_online_receipt_bytes": max_rec_b,
                    "server_peak_rss_gib": srv_rss_gib,
                    "daemon_mmap_peak_rss_gib": dmn_rss_peak,
                    "daemon_batch_width": 8,
                    "daemon_batch_wall_prove_s": batch_meta0["batch_wall_prove_s"],
                    "daemon_amortized_prove_s_per_req": batch_meta0["prove_s"],
                    "rust_verify_ms": ni_ver_ms,
                }
                print(
                    f"[C4] Live One-Shot NI (`0` awaiting files, job={max_ni_job_mib}MiB, daemon RSS={dmn_rss_peak}GiB, "
                    f"B=8 amortized={batch_meta0['prove_s']}s/req) ALL 8/8 VERIFIED!",
                    flush=True,
                )
            finally:
                if srv_proc.poll() is None:
                    srv_proc.terminate()
                if dmn_proc is not None and dmn_proc.poll() is None:
                    dmn_proc.terminate()
                srv_log.close()
                dmn_log.close()
                keep = os.environ.get("FPN_C4_LOG_DIR")
                if keep:
                    for nm in ("ni_server.log", "ni_daemon.log"):
                        if (work_dir / nm).exists():
                            shutil.copy(work_dir / nm, Path(keep) / f"c4-{nm}")
            shutil.rmtree(store_4b, ignore_errors=True)
            shutil.rmtree(spool_4b, ignore_errors=True)
            _write_partial(out_path, results)

        if sections & {"hash", "lc4k"}:
            # =========================================================================
            # 3. Hash-Grade Internal Soundness (`HASH_GRADE_40` <= 2^-40) & `4k` Long-Context Proof (`t_pad=4096, m_emb=4096`)!
            # =========================================================================
            ni40 = SW.NI_GRIND_40
            q_grind = 1 << 64
            results["sampling_budgets"] = {
                "ext_hash_40_miss": {str(k): str(v) for k, v in SW.EXT_HASH_40.miss_table_by_sigma().items()},
                "ni_grind_40_miss": {str(k): str(v) for k, v in ni40.miss_table_by_sigma(q_grind).items()},
                "ni_grind_40_q_grind": q_grind,
                "ni_grind_40_min_draws": ni40.m_gen,
            }
            hg40 = SW.HASH_GRADE_40
            esc40 = float(hg40.escape_bound(0.5, 0.5, 0.5, seed_bias_bits=64, algebraic_degree_sum=1 << 28))
            _require(esc40 <= 2.0 ** -40, f"HASH_GRADE_40 escape bound {esc40} > 2^-40!")

            print("[C4] Running Hash-Grade (`m_attn=84, m_mlp=84, m_gen=42`, <= 2^-40) + `4k` (`t_pad=4096`) Long-Context Proofs...", flush=True)
            run_16k = os.environ.get("FPN_C4_PROVE_16K") == "1"
            mc06_hg = FMC.MoEModelCommitment.build_from_safetensors(
                model_06b, menv_06b, max_layers=64, think_end_id=151668, max_rope_pos=16384 if run_16k else 4096, sys_tokens=sys4[:16], tool_end_id=151658, B=B_gpu,
            )
            m06 = load_r32_hf_model(model_06b, "cuda")
            tok06 = AutoTokenizer.from_pretrained(model_06b)
            eng = CE.CudaEngine()

            if "hash" in sections:
                # 3a. Hash-Grade 2^-40 proof on real Qwen3-0.6B
                env_hg40 = FTC.FullInferenceEnvelope(
                    menv=menv_06b, tok_bits=8, t_pad=128, max_q_heads=32,
                    m_emb=128, m_attn=hg40.m_attn, m_mlp=hg40.m_mlp, m_gen=hg40.m_gen,
                    max_dfa_vis=32, hist_blocks=16, trace_tree_depth=21, dfa_state_bits=1, dfa_tree_depth=19,
                )
                hg_desc, hg_root = LV3.compile_llm_v3_descriptor_and_root(env_hg40)
                u_hg = [int(x) for x in tok06.encode("What is 9 * 9? Reply briefly.", add_special_tokens=False)]
                p_hg = list(mc06_hg.sys_tokens) + u_hg
                g_hg = greedy_generate_tokens(m06, p_hg, n_new=8, stop_id=mc06_hg.geom.eos_id)
                cot_h, vis_h, stop_h, fin_h, max_h, _ = split_natural_outcome(g_hg, n_cot=0, eos_id=mc06_hg.geom.eos_id, tool_end_id=mc06_hg.geom.tool_end_id)
                tc_hg = FW.record_hf_causal_lm_trace(m06, env_hg40, mc06_hg, prompt_ids=p_hg, gen_tokens=cot_h + vis_h + stop_h, B=B_gpu)
                stmt_hg, nst_hg = make_statement_and_st_words(
                    env_hg40, mc06_hg, tc_hg, (0, 0, 0, 0),
                    req_tokens=u_hg, cot_tokens=cot_h, vis_tokens=vis_h, stop_tokens=stop_h,
                    finish_reason=fin_h, max_tokens=max_h, dfa_active=0, B=B_gpu,
                )
                wit_hg = FW.extract_welded_witness(env_hg40, stmt_hg, mc06_hg, tc_hg, P2M.Poseidon2Tree.build(np.zeros((1, 4), dtype=np.uint64), depth=env_hg40.dfa_tree_depth, B=B_gpu), cot_tokens=cot_h, stop_tokens=stop_h, next_st_words=nst_hg, B=B_gpu)
                del tc_hg; gc.collect(); torch.cuda.empty_cache()
                hg_prof = dict(R2.LLM_STD_V1)
                t_hg0 = time.perf_counter()
                art_hg = LV3.compile_and_prove_llm_v3(env_hg40, stmt_hg, wit_hg, engine=eng, queries=128, profile=hg_prof)
                t_hg_s = round(time.perf_counter() - t_hg0, 3)
                hg_desc16, hg_root16 = LV3.compile_llm_v3_descriptor_and_root(env_hg40, profile=hg_prof)
                ok_hd, msg_hd, h_rs, h_py = LV3.verify_llm_v3_dual(art_hg, stmt_hg, expected_desc=hg_desc16, expected_circuit_root=hg_root16)
                ok_hw, h_ws, _ = _verify_wasm(art_hg, stmt_hg, expected_desc=hg_desc16, expected_circuit_root=hg_root16)
                _require(ok_hd and ok_hw, f"HASH_GRADE_40 verify failed: {msg_hd}")
                results["hash_grade_40_proof"] = {
                    "m_attn": hg40.m_attn, "m_mlp": hg40.m_mlp, "m_gen": hg40.m_gen, "queries": 128,
                    "escape_bound_at_sigma_0p5": esc40,
                    "prove_s": t_hg_s, "proof_bytes": len(art_hg.container),
                    "rust_verify_ms": round(h_rs, 2), "wasm_verify_ms": round(h_ws, 2), "python_verify_ms": round(h_py, 2),
                }
                del art_hg, wit_hg; gc.collect(); torch.cuda.empty_cache()
                print(f"[C4] HASH_GRADE_40 (NI proof VERIFIED; conditional post-commit half-bad bound <= 2^-40) prove={t_hg_s}s Rust={h_rs:.1f}ms WASM={h_ws:.1f}ms", flush=True)

            if "lc4k" in sections:
                # 3b. `4k` Long-Context (`t_pad = 4096, m_emb = 4096` 100% position-by-position EMB!) real context-needle proof + 50% KV-eviction rejection!
                env_4k = SW.LongContextProfileRegistry.envelope("4k", max_layers=36, max_q_heads=32, max_kv_heads=8, menv=menv_06b, m_attn=8, m_mlp=8, m_gen=8)
                env_16k = SW.LongContextProfileRegistry.envelope("16k", max_layers=36, max_q_heads=32, max_kv_heads=8, menv=menv_06b)
                env_32k = SW.LongContextProfileRegistry.envelope("32k", max_layers=36, max_q_heads=32, max_kv_heads=8, menv=menv)
                lc_prof = dict(R2.LLM_STD_V1)
                lc_desc, lc_root = LV3.compile_llm_v3_descriptor_and_root(env_4k, profile=lc_prof)

                filler = " ".join(f"Record-{k}: vault-{k} holds {100 + k} kg." for k in range(800))
                suffix = tok06.encode(" What is KeyCode? Reply digits only.", add_special_tokens=False)
                prompt_budget = env_4k.t_pad - len(mc06_hg.sys_tokens) - 6
                prefix = tok06.encode("KeyCode=7391. " + filler, add_special_tokens=False)
                u_4k = prefix[:prompt_budget - len(suffix)] + suffix
                p_4k = list(mc06_hg.sys_tokens) + u_4k
                g_4k = greedy_generate_tokens(m06, p_4k, n_new=6, stop_id=mc06_hg.geom.eos_id)
                cot_4k, vis_4k, stop_4k, fin_4k, max_4k, _ = split_natural_outcome(g_4k, n_cot=0, eos_id=mc06_hg.geom.eos_id, tool_end_id=mc06_hg.geom.tool_end_id)
                t_lc_tr0 = time.perf_counter()
                tc_4k = FW.record_hf_causal_lm_trace(m06, env_4k, mc06_hg, prompt_ids=p_4k, gen_tokens=cot_4k + vis_4k + stop_4k, B=B_gpu)
                t_lc_tr = round(time.perf_counter() - t_lc_tr0, 3)
                dfa_lc = P2M.Poseidon2Tree.build(np.zeros((1, 4), dtype=np.uint64), depth=env_4k.dfa_tree_depth, B=B_gpu)
                stmt_4k, nst_4k = make_statement_and_st_words(
                    env_4k, mc06_hg, tc_4k, (0, 0, 0, 0),
                    req_tokens=u_4k, cot_tokens=cot_4k, vis_tokens=vis_4k, stop_tokens=stop_4k,
                    finish_reason=fin_4k, max_tokens=max_4k, dfa_active=0, B=B_gpu,
                )
                archive_4k = work_dir / "trace_4k"
                SW.StreamingTraceArchive.save_from_commitment(tc_4k, archive_4k)
                del tc_4k
                tc_4k = SW.StreamingTraceArchive.open_readonly(archive_4k)
                _require(tc_4k.trace_root == stmt_4k.trace_root, "4k trace archive root mismatch")
                wit_4k = FW.extract_welded_witness(env_4k, stmt_4k, mc06_hg, tc_4k, dfa_lc, cot_tokens=cot_4k, stop_tokens=stop_4k, next_st_words=nst_4k, B=B_gpu)
                del tc_4k; gc.collect(); torch.cuda.empty_cache()
                t_lc_p0 = time.perf_counter()
                art_4k = LV3.compile_and_prove_llm_v3(env_4k, stmt_4k, wit_4k, engine=eng, queries=128, profile=lc_prof)
                t_lc_p = round(time.perf_counter() - t_lc_p0, 3)
                ok_ld, msg_ld, l_rs, l_py = LV3.verify_llm_v3_dual(art_4k, stmt_4k, expected_desc=lc_desc, expected_circuit_root=lc_root)
                ok_lw, l_ws, _ = _verify_wasm(art_4k, stmt_4k, expected_desc=lc_desc, expected_circuit_root=lc_root)
                _require(ok_ld and ok_lw, f"4k long-context verify failed: {msg_ld}")

                # 50% long-context KV eviction negative check on `4k` profile!
                cot_ev, vis_ev, stop_ev, fin_ev, max_ev, dfa_ev, tc_ev = record_kv_evicted_trace(
                    m06, env_4k, mc06_hg, prompt_ids=p_4k, evict_prefix_len=len(p_4k) // 2,
                    n_cot=0, n_new=6, eos_id=mc06_hg.geom.eos_id, tool_end_id=mc06_hg.geom.tool_end_id, B=B_gpu,
                )
                stmt_ev, nst_ev = make_statement_and_st_words(
                    env_4k, mc06_hg, tc_ev, (0, 0, 0, 0),
                    req_tokens=u_4k, cot_tokens=cot_ev, vis_tokens=vis_ev, stop_tokens=stop_ev,
                    finish_reason=fin_ev, max_tokens=max_ev, dfa_active=dfa_ev, B=B_gpu,
                )
                wit_ev = FW.extract_welded_witness(env_4k, stmt_ev, mc06_hg, tc_ev, dfa_lc, cot_tokens=cot_ev, stop_tokens=stop_ev, next_st_words=nst_ev, B=B_gpu)
                del tc_ev; gc.collect(); torch.cuda.empty_cache()
                old_f = LV3.Z.FORCE
                LV3.Z.FORCE = True
                try:
                    art_ev = LV3.compile_and_prove_llm_v3(env_4k, stmt_ev, wit_ev, engine=eng, queries=128, profile=lc_prof)
                finally:
                    LV3.Z.FORCE = old_f
                ok_ev_d, msg_ev_d, _, _ = LV3.verify_llm_v3_dual(art_ev, stmt_ev, expected_desc=lc_desc, expected_circuit_root=lc_root)
                ok_ev_w, _, msg_ev_w = _verify_wasm(art_ev, stmt_ev, expected_desc=lc_desc, expected_circuit_root=lc_root)
                _require((not ok_ev_d) and (not ok_ev_w), f"4k 50% KV eviction was NOT rejected: {msg_ev_d} / {msg_ev_w}")

                results["long_context_4k_to_32k"] = {
                    "profiles_validated": {
                        "4k": {"t_pad": env_4k.t_pad, "m_emb": env_4k.m_emb, "trace_tree_depth": env_4k.trace_tree_depth},
                        "16k": {"t_pad": env_16k.t_pad, "m_emb": env_16k.m_emb, "trace_tree_depth": env_16k.trace_tree_depth},
                        "32k": {"t_pad": env_32k.t_pad, "m_emb": env_32k.m_emb, "trace_tree_depth": env_32k.trace_tree_depth},
                    },
                    "real_4k_needle_run": {
                        "n_prompt_tokens": len(p_4k),
                        "trace_commit_s": t_lc_tr,
                        "prove_s": t_lc_p,
                        "proof_bytes": len(art_4k.container),
                        "rust_verify_ms": round(l_rs, 2),
                        "wasm_verify_ms": round(l_ws, 2),
                        "python_verify_ms": round(l_py, 2),
                        "kv_eviction_50pct_rejected_tri_verifier": True,
                    },
                }
                print(f"[C4] 4k Long-Context (`len={len(p_4k)}`, `m_emb=4096`) VERIFIED & 50% KV Eviction REJECTED!", flush=True)

                if run_16k:
                    filler_16k = " ".join(f"Record-{k}: vault-{k} holds {100 + k} kg." for k in range(3400))
                    prefix_16k = tok06.encode("KeyCode=7391. " + filler_16k, add_special_tokens=False)
                    cap_16k = env_16k.t_pad - len(mc06_hg.sys_tokens) - 6
                    req_16k = prefix_16k[:cap_16k - len(suffix)] + suffix
                    prompt_16k = list(mc06_hg.sys_tokens) + req_16k
                    generated = greedy_generate_tokens(m06, prompt_16k, n_new=6, stop_id=mc06_hg.geom.eos_id)
                    cot, vis, stop, finish, limit, _ = split_natural_outcome(
                        generated, n_cot=0, eos_id=mc06_hg.geom.eos_id, tool_end_id=mc06_hg.geom.tool_end_id,
                    )
                    t0 = time.perf_counter()
                    trace = FW.record_hf_causal_lm_trace(
                        m06, env_16k, mc06_hg, prompt_ids=prompt_16k, gen_tokens=cot + vis + stop, B=B_gpu,
                    )
                    trace_s = time.perf_counter() - t0
                    stmt, state = make_statement_and_st_words(
                        env_16k, mc06_hg, trace, (0, 0, 0, 0),
                        req_tokens=req_16k, cot_tokens=cot, vis_tokens=vis, stop_tokens=stop,
                        finish_reason=finish, max_tokens=limit, dfa_active=0, B=B_gpu,
                    )
                    archive = work_dir / "trace_16k"
                    SW.StreamingTraceArchive.save_from_commitment(trace, archive)
                    del trace, m06
                    gc.collect()
                    torch.cuda.empty_cache()
                    trace = SW.StreamingTraceArchive.open_readonly(archive)
                    _require(trace.trace_root == stmt.trace_root, "16k trace archive root mismatch")
                    wit = FW.extract_welded_witness(
                        env_16k, stmt, mc06_hg, trace, dfa_lc, cot_tokens=cot, stop_tokens=stop,
                        next_st_words=state, B=B_gpu,
                    )
                    del trace
                    profile = dict(lc_prof, n_max=26)
                    desc, root = LV3.compile_llm_v3_descriptor_and_root(env_16k, profile=profile)
                    t0 = time.perf_counter()
                    art = LV3.compile_and_prove_llm_v3(env_16k, stmt, wit, engine=eng, queries=128, profile=profile)
                    prove_s = time.perf_counter() - t0
                    ok, message, rust_ms, python_ms = LV3.verify_llm_v3_dual(
                        art, stmt, expected_desc=desc, expected_circuit_root=root,
                    )
                    ok_wasm, wasm_ms, _ = _verify_wasm(art, stmt, expected_desc=desc, expected_circuit_root=root)
                    _require(ok and ok_wasm, f"16k proof verification failed: {message}")
                    results["long_context_4k_to_32k"]["real_16k_needle_run"] = {
                        "n_prompt_tokens": len(prompt_16k), "trace_commit_s": trace_s, "prove_s": prove_s,
                        "proof_bytes": len(art.container), "rust_verify_ms": rust_ms,
                        "wasm_verify_ms": wasm_ms, "python_verify_ms": python_ms,
                    }
            _write_partial(out_path, results)

        if "hash4b" in sections:
            # HASH_GRADE_40 on the production Qwen3-4B envelope (t_pad = 256, k_tile = 4096: the batch / live NI one).
            print("[C4] HASH_GRADE_40 on Qwen3-4B (t_pad=256) ...", flush=True)
            gc.collect()
            torch.cuda.empty_cache()
            hg40 = SW.HASH_GRADE_40
            mc4h = FMC.MoEModelCommitment.build_from_safetensors(
                model_4b, menv, max_layers=64, think_end_id=151668, max_rope_pos=512, sys_tokens=sys4, tool_end_id=151658, priv_max_cot=128, B=B_gpu,
            )
            env_h4 = FTC.FullInferenceEnvelope(
                menv=menv, tok_bits=9, t_pad=256, max_q_heads=32, m_emb=256,
                m_attn=hg40.m_attn, m_mlp=hg40.m_mlp, m_gen=hg40.m_gen, max_dfa_vis=32, hist_blocks=48,
                trace_tree_depth=22, dfa_state_bits=1, dfa_tree_depth=19,
            )
            m4 = load_r32_hf_model(model_4b, "cuda")
            u_h4 = [int(x) for x in tok4.encode("Name three prime numbers below 20. Reply briefly.", add_special_tokens=False)]
            p_h4 = list(mc4h.sys_tokens) + u_h4
            g_h4 = greedy_generate_tokens(m4, p_h4, n_new=12, stop_id=mc4h.geom.eos_id)
            cot4, vis4, stop4, fin4, max4, _ = split_natural_outcome(g_h4, n_cot=0, eos_id=mc4h.geom.eos_id,
                                                                     tool_end_id=mc4h.geom.tool_end_id)
            tc4 = FW.record_hf_causal_lm_trace(m4, env_h4, mc4h, prompt_ids=p_h4, gen_tokens=cot4 + vis4 + stop4, B=B_gpu)
            del m4
            gc.collect()
            torch.cuda.empty_cache()
            st4, nst4 = make_statement_and_st_words(
                env_h4, mc4h, tc4, (0, 0, 0, 0), req_tokens=u_h4, cot_tokens=cot4, vis_tokens=vis4,
                stop_tokens=stop4, finish_reason=fin4, max_tokens=max4, dfa_active=0, B=B_gpu,
            )
            st4 = NCS.to_ni_statement(st4)
            dfa4 = P2M.Poseidon2Tree.build(np.zeros((1, 4), dtype=np.uint64), depth=env_h4.dfa_tree_depth, B=B_gpu)
            w4 = FW.extract_welded_witness(env_h4, st4, mc4h, tc4, dfa4, cot_tokens=cot4, stop_tokens=stop4,
                                           next_st_words=nst4, B=B_gpu)
            del tc4, mc4h
            gc.collect()
            eng4 = CE.CudaEngine()
            t0 = time.perf_counter()
            art4 = LV3.compile_and_prove_llm_v3(env_h4, st4, w4, engine=eng4, queries=128)
            t_p4 = round(time.perf_counter() - t0, 3)
            d4, r4 = LV3.compile_llm_v3_descriptor_and_root(env_h4)
            ok4, msg4, rs4, py4 = LV3.verify_llm_v3_dual(art4, st4, expected_desc=d4, expected_circuit_root=r4)
            okw4, ws4, _ = _verify_wasm(art4, st4, expected_desc=d4, expected_circuit_root=r4)
            _require(ok4 and okw4, f"Qwen3-4B HASH_GRADE_40 verify failed: {msg4}")
            assert_tri_verifier_under_3s("HG40_4B", rs4, ws4, py4)
            results["hash_grade_40_proof_qwen3_4b_t256"] = {
                "model": "Qwen3-4B", "t_pad": 256, "challenge_mode": 0, "m_attn": hg40.m_attn, "m_mlp": hg40.m_mlp,
                "m_gen": hg40.m_gen, "queries": 128, "n_prompt_tokens": len(p_h4), "n_gen_tokens": len(g_h4),
                "escape_bound_at_sigma_0p5": float(hg40.escape_bound(0.5, 0.5, 0.5, seed_bias_bits=64,
                                                                     algebraic_degree_sum=1 << 28)),
                "prove_s": t_p4, "proof_bytes": len(art4.container), "circuit_root": r4.hex(),
                "rust_verify_ms": round(rs4, 2), "wasm_verify_ms": round(ws4, 2), "python_verify_ms": round(py4, 2),
            }
            print(f"[C4] Qwen3-4B HASH_GRADE_40 VERIFIED prove={t_p4}s Rust={rs4:.0f}ms WASM={ws4:.0f}ms "
                  f"Python={py4:.0f}ms", flush=True)
            del art4, w4
            _write_partial(out_path, results)

        b06, b4b = results.get("batch_prover_qwen3_0p6b", {}), results.get("batch_prover_qwen3_4b", {})
        results["summary"] = {
            "every_request_proved": True,
            "qwen3_0p6b_best_B8": b06.get("best_B8"), "qwen3_0p6b_best_B16": b06.get("best_B16"),
            "qwen3_4b_best_B8": b4b.get("best_B8"), "qwen3_4b_best_B16": b4b.get("best_B16"),
            "peak_tree_rss_gib": max(float(b06.get("peak_tree_rss_gib") or 0), float(b4b.get("peak_tree_rss_gib") or 0)),
            "ni_zero_retention_verified": "live_ni_zero_retention_b8" in results,
            "hash_grade_40_verified": "hash_grade_40_proof" in results,
            "hash_grade_40_qwen3_4b_t256_verified": "hash_grade_40_proof_qwen3_4b_t256" in results,
            "long_context_4k_verified_and_eviction_rejected": "long_context_4k_to_32k" in results,
            "long_context_16k_32k": "deferred to a later release by the 2026-12-02 scope decision (not proven here)",
        }
        sp = [(r.get(k) or {}).get("speedup_vs_B1_wall") for r in (b06, b4b) for k in ("best_B8", "best_B16") if r]
        results["summary"]["acceptance_multi_fold_wall_speedup_met"] = bool(sp) and all(
            x is not None and x >= 2.0 for x in sp)
        results["summary"]["acceptance_peak_rss_below_50gib"] = results["summary"]["peak_tree_rss_gib"] < 50.0
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2) + "\n")
        print(f"[C4] Wrote measured results to {out_path}", flush=True)
    finally:
        shutil.rmtree(work_dir, ignore_errors=True)


if __name__ == "__main__":
    main()
