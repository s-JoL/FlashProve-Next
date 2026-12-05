#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C2 Live `vLLM 0.33` FULL CUDA-Graph Closed-Loop, Zero-Trust Client, & Privacy Benchmark (RTX 6000D).

Verifies the live vLLM CUDA-graph serving loop, post-commit challenges, and commercial API invariants:

  Part 1 — Honest Online Serving Throughput & Latency Overhead (Isolated Subprocesses on `Qwen3-4B`):
    * `stock_r32`: unmodified `vLLM 0.33` (`enforce_eager=False` FULL_AND_PIECEWISE CUDA Graph,
      `allow_bf16_reduced_precision_reduction=False`, identical `sys_tokens + req_tokens` prompts).
    * `fpn_capture_cudagraph`: `load_format="fpn_capture"` (`CaptureTier.FULL_NO_KV`, `capture_norm_outputs=False`,
      FULL CUDA Graph, zero-sync ring + async DMA `PageStore`).
    * `fpn_full_online_cpre`: `fpn_capture` + GPU `PageStore -> trace_root` (the ONE unified builder, root-only,
      verified bit-identical to the offline full `FullTraceCommitment.trace_root`) + salted `St_new` + `C_pre` + `<= 1 KiB`
      `fpn_receipt` + constant `8,192 B` `state_blob` + durable `awaiting_challenge` disk persistence.
    * Gate (`GOAL.md:84`): online throughput retention `full_tps >= 0.50 * base_tps` (slowdown overhead `<= 100%`),
      `len(fpn_receipt_json) <= 1024 B`, stateless `fpn_*` wire extension `<= 1024 B`.

  Part 2 — Live HTTP `fpn_vllm_server.py` (FULL CUDA Graph) + Offline Release Pinning + Two-Phase Challenge:
    * Offline Release-Channel Pinning: unified `MoEModelCommitment` + `client_release_manifest.json` (`approved_model_id_hex`
      + `native_ckpt_digest_fp2`) are built & 100% value+Merkle reconciled BEFORE `fpn_vllm_server.py` starts.
      `ZeroTrustClient` is instantiated STRICTLY from `client_release_manifest.json` before contacting the server.
    * Two-Phase Post-Commit `c_ext` & Fail-Closed Protocol Checks:
        - Rejects `c_ext` in initial `/v1/chat/completions` (`HTTP 400` `precommit_challenge_forbidden`);
        - Rejects caller `role == "system"` (`HTTP 400` `caller_system_role_unsupported`);
        - Returns `HTTP 428` (`awaiting_challenge`) if polled before challenge;
        - Rejects rogue server receipt signed under unapproved `model_id` (`S8b`) BEFORE issuing `c_ext`;
        - Pins `c_pre` first, submits fresh 256-bit `c_ext` to `POST /v1/proofs/{id}/challenge` (`HTTP 202`),
          and rejects replay/second `c_ext` (`HTTP 409`).
    * Live Scenarios (`<= 3.0 s` across Rust CLI, WASM32, & Detached Python on EVERY scenario):
        (S1) Concurrent continuous-batched HTTP requests + verified positive `mounted_prefix_pages > 0`
             in operator-only `0600` telemetry (`0` cache/timing side-channels in public HTTP response!)
        (S2) Natural multi-token `<think>...</think>` CoT reasoning stripped (`</think>` boundary enforced,
             `0` CoT leak, `0` `eos_id` leak, base64 `fpn_state_blob` `<= 16 KiB` wire / exact `8,192 B` binary)
        (S2b) `length`-finish thinking request (`priv_max_cot` exhausted): proves `max_tokens` & `n_vis` do NOT reveal `n_cot`
        (S3) Multi-turn `Turn 0 -> Turn 1` via salted `St_prev -> St_new` + constant `8,192 B` `state_blob`:
             verifies decoded `pub.bin` on Turn 1 discloses ZERO tokens of Turn 0's private `<think>` CoT + tampered `state_blob` `HTTP 400`
        (S4) Normal early `tool_use` termination (`finish_reason == "tool_use"`, `tool_calls[0]["function"]["raw"]`
             verified against `vis_tokens` + negative tamper check, `0` `tool_end_id` in `pub.bin`)
        (S5) `max_tokens = 0` prefill-only boundary (`n_gen = 0`, `vis_tokens = []`)
        (S6) Compound Strict JSON Schema (`{"type":"array","items":{"type":"boolean"},"enum":[[],[True],[True,False]],"minItems":1,"maxItems":2}`)
             verified 100% in-circuit via zero-stop-ID client-compiled `dfa_root` + `S6b` `max_tokens=1` truncation refusal
        (S7) Negative white-box JSON Schema forgery (`"[]"` in `enum` but violating `minItems: 1` -> REJECTED across Rust, WASM32, & Python!)
        (S8) Negative Zero-Trust Client Mismatch Suite -> REJECTED across Rust, WASM32, & Python!
"""
from __future__ import annotations

import argparse
import base64
import concurrent.futures
import copy
import json
import os
import pickle
import secrets
import shutil
import socket
import stat
import subprocess
import sys
import tempfile
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path

# Keep the Zero-Trust Client / orchestrator process strictly CPU-only (`0` CUDA contexts on GPU 0!)
# so `fpn_vllm_server.py` and `run_throughput_worker` never incur cross-process GPU context-switching.
_GPU_CHILD_ENV = dict(os.environ)
os.environ["CUDA_VISIBLE_DEVICES"] = ""

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "prover", REPO_ROOT / "serve", REPO_ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_verify_ref import relation2 as VR2  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import json_dfa as JD  # noqa: E402
from prover.fpn_prover.runtime import state_seal as SS  # noqa: E402

VERIFIER_GATE_MS = 3000.0


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _git_rev() -> str:
    env_rev = os.environ.get("FPN_GIT_REV", "").strip()
    if env_rev:
        return env_rev
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, text=True, stderr=subprocess.DEVNULL
        ).strip()
    except Exception:
        return "unknown"


def assert_tri_verifier_under_3s(case_name: str, rs_ms: float, wasm_ms: float, py_ms: float) -> None:
    for v_nm, ms in (("Rust", rs_ms), ("WASM32", wasm_ms), ("Python", py_ms)):
        _require(
            ms <= VERIFIER_GATE_MS,
            f"{case_name}: {v_nm} verification took {ms:.2f} ms > locked {VERIFIER_GATE_MS:.0f} ms (3.0 s) gate!",
        )


def render_public_tools_header(tools: list, tool_choice=None) -> str:
    canon_tools = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    tc_str = "" if tool_choice is None else f"\ntool_choice={json.dumps(tool_choice, sort_keys=True, separators=(',', ':'), ensure_ascii=False)}"
    return (
        "<|im_start|>user\n"
        "Available tools (emit `<tool_call>{\"name\":...,\"arguments\":...}</tool_call>` when invoking a tool):\n"
        f"{canon_tools}{tc_str}<|im_end|>\n"
    )


def render_public_chat_text(body: dict) -> tuple[str, bool]:
    fpn_cfg = body.get("fpn") or {}
    thinking = bool(fpn_cfg.get("thinking", body.get("enable_thinking", False)))
    if isinstance(body.get("prompt"), str):
        return body["prompt"], thinking
    raw_in = body.get("messages") if body.get("messages") is not None else body.get("input")
    if raw_in is None:
        msgs: list = []
    elif isinstance(raw_in, str):
        msgs = [{"role": "user", "content": raw_in}]
    elif isinstance(raw_in, list):
        msgs = raw_in
    else:
        raise ValueError("invalid_request")
    parts: list[str] = []
    if isinstance(body.get("tools"), list) and body["tools"]:
        parts.append(render_public_tools_header(body["tools"], body.get("tool_choice")))
    for m in msgs:
        if isinstance(m, str):
            parts.append(f"<|im_start|>user\n{m}<|im_end|>\n")
        elif isinstance(m, dict):
            role = str(m.get("role", "user"))
            if role == "system":
                raise ValueError("caller_system_role_unsupported")
            if role not in ("user", "assistant", "tool"):
                raise ValueError("unsupported_message_role")
            content = m.get("content", "")
            if isinstance(content, list):
                content = "".join(str(b.get("text", "")) for b in content if isinstance(b, dict))
            parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    parts.append("<think>\n" if thinking else "<think>\n\n</think>\n\n")
    return "".join(parts), thinking


def _verify_wasm(art, stmt: FTC.FullInferenceStatement) -> tuple[bool, float, str]:
    """Verify `(proof.fpn2, desc.bin, pub.bin)` strictly inside a detached, isolated CPU subprocess
    (`CUDA_VISIBLE_DEVICES=""`, `PYTHONPATH=""`, `cwd="/tmp"`, zero prover/GPU imports)."""
    wasm_path = REPO_ROOT / "core" / "wasm" / "target" / "wasm32-unknown-unknown" / "release" / "fpn_wasm.wasm"
    wasm_mjs = REPO_ROOT / "core" / "wasm" / "fpn_verify.mjs"
    if not wasm_path.exists():
        return False, 0.0, f"missing {wasm_path}"
    pub_bytes = stmt.public_inputs_bytes()
    c_root = bytes(art.circuit_root)
    s_dig = bytes(stmt.digest())
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": "",
    }
    with tempfile.TemporaryDirectory(prefix="fpn_c2_wasm_") as td:
        td_p = Path(td)
        p_desc, p_pub, p_prf = td_p / "desc.bin", td_p / "pub.bin", td_p / "proof.bin"
        p_desc.write_bytes(art.desc)
        p_pub.write_bytes(pub_bytes)
        p_prf.write_bytes(art.container)
        if shutil.which("node") is not None:
            js = f"""
import fs from "node:fs";
import {{ performance }} from "node:perf_hooks";
const t0 = performance.now();
import {{ loadVerifier }} from {json.dumps(str(wasm_mjs))};
const v = await loadVerifier({json.dumps(str(wasm_path))});
const proof = fs.readFileSync({json.dumps(str(p_prf))});
const circuitDesc = fs.readFileSync({json.dumps(str(p_desc))});
const publicInputs = fs.readFileSync({json.dumps(str(p_pub))});
const r = v.verifyRelation2({{
  proof, circuitDesc, publicInputs,
  circuitRoot: {json.dumps(c_root.hex())},
  stmtDigest: {json.dumps(s_dig.hex())}
}});
const ms = performance.now() - t0;
console.log(JSON.stringify({{ ...r, ms }}));
process.exit(r.ok ? 0 : 2);
"""
            proc = subprocess.run(
                ["node", "--input-type=module", "-e", js],
                capture_output=True, text=True, timeout=60, cwd="/tmp", env=clean_env,
            )
            if proc.returncode not in (0, 2):
                raise RuntimeError(f"isolated-node-wasm32 crash (rc={proc.returncode}): {(proc.stdout + proc.stderr).strip()}")
            dat = json.loads(proc.stdout.strip().splitlines()[-1])
            if proc.returncode == 0 and dat.get("ok") is True:
                return True, float(dat["ms"]), "VERIFIED (isolated-node-wasm32)"
            err_code = str(dat.get("error") or dat.get("reason") or "")
            _require(err_code.startswith("E_"), f"isolated-node-wasm32 rejected without cryptographic E_* code: {dat}")
            return False, float(dat.get("ms", 0.0)), f"REJECTED: {err_code} (isolated-node-wasm32)"

        py_wasm = f"""
import json, sys, time
from pathlib import Path
import wasmtime
forbidden = [m for m in sys.modules if m == "prover" or m.startswith("fpn_prover") or m in ("torch", "cupy")]
if forbidden:
    raise RuntimeError(f"Forbidden modules in isolated WASM subprocess: {{forbidden}}")
p_prf = Path({json.dumps(str(p_prf))}).read_bytes()
p_desc = Path({json.dumps(str(p_desc))}).read_bytes()
p_pub = Path({json.dumps(str(p_pub))}).read_bytes()
c_root = bytes.fromhex({json.dumps(c_root.hex())})
s_dig = bytes.fromhex({json.dumps(s_dig.hex())})
t0 = time.perf_counter()
cfg = wasmtime.Config()
cfg.wasm_simd = True
eng = wasmtime.Engine(cfg)
mod = wasmtime.Module.from_file(eng, {json.dumps(str(wasm_path))})
store = wasmtime.Store(eng)
inst = wasmtime.Instance(store, mod, [])
ex = inst.exports(store)
mem = ex["memory"]
alloc_fn = ex["fpn_alloc"]
free_fn = ex["fpn_free"]
ver_fn = ex["fpn_verify_relation2_pub_wasm"]
err_ptr_fn = ex["fpn_error_ptr"]
err_len_fn = ex["fpn_error_len"]
held = []
def _put(b: bytes) -> int:
    ptr = int(alloc_fn(store, len(b))) & 0xFFFFFFFF
    if ptr == 0:
        raise RuntimeError(f"fpn_alloc({{len(b)}}) failed")
    held.append((ptr, len(b)))
    mem.write(store, b, ptr)
    return ptr
try:
    pp = _put(p_prf); dp = _put(p_desc); ip = _put(p_pub); rp = _put(c_root); sp = _put(s_dig)
    rc = int(ver_fn(store, pp, len(p_prf), dp, len(p_desc), ip, len(p_pub), rp, sp, 0))
    dt_ms = (time.perf_counter() - t0) * 1000.0
    ep = int(err_ptr_fn(store, rc)) & 0xFFFFFFFF
    el = int(err_len_fn(store, rc)) & 0xFFFFFFFF
    emsg = bytes(mem.read(store, ep, ep + el)).decode("utf-8", errors="replace")
    print("FPN_WASM_JSON:" + json.dumps({{"rc": rc, "ms": dt_ms, "msg": emsg}}))
    sys.exit(0 if rc == 0 else 2)
finally:
    for p, n in held:
        free_fn(store, p, n)
"""
        proc = subprocess.run(
            [sys.executable, "-c", py_wasm],
            capture_output=True, text=True, timeout=60, cwd="/tmp", env=clean_env,
        )
        if proc.returncode not in (0, 2):
            raise RuntimeError(f"isolated-wasmtime-wasm32 crash (rc={proc.returncode}): {(proc.stdout + proc.stderr).strip()}")
        out_ln = [ln for ln in proc.stdout.splitlines() if ln.startswith("FPN_WASM_JSON:")]
        _require(bool(out_ln), f"Missing FPN_WASM_JSON in isolated WASM output: {proc.stdout}")
        dat = json.loads(out_ln[-1][len("FPN_WASM_JSON:"):])
        dt_ms = float(dat["ms"])
        emsg = str(dat["msg"])
        if proc.returncode == 0 and int(dat["rc"]) == 0:
            return True, dt_ms, f"{emsg} (isolated-wasmtime-wasm32)"
        _require("E_" in emsg, f"isolated-wasmtime-wasm32 non-zero rc={dat['rc']} without E_* code: {emsg!r}")
        return False, dt_ms, f"REJECTED: {emsg} (isolated-wasmtime-wasm32)"

FINISH_STR_TO_CODE = {"stop": 0, "length": 1, "tool_use": 2}
FORBIDDEN_PUBLIC_HTTP_KEYS = frozenset({"fpn_timings", "fpn_req_tokens", "prefix_pages_reused", "page_store_stats"})


def _free_port() -> int:
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.bind(("127.0.0.1", 0))
        return int(s.getsockname()[1])


def _http_json(method: str, url: str, body: dict | None = None, timeout: float = 180.0) -> tuple[int, dict]:
    data = json.dumps(body).encode("utf-8") if body is not None else None
    headers = {"Content-Type": "application/json"} if data is not None else {}
    req = urllib.request.Request(url, data=data, headers=headers, method=method)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as e:
        raw = e.read().decode("utf-8", errors="replace")
        try:
            return e.code, json.loads(raw)
        except Exception:
            return e.code, {"raw": raw}


def _http_bytes(url: str, timeout: float = 60.0) -> tuple[int, bytes, dict]:
    req = urllib.request.Request(url, method="GET")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return resp.status, resp.read(), {k.lower(): v for k, v in resp.headers.items()}
    except urllib.error.HTTPError as e:
        return e.code, e.read(), {}


def _contains_subseq(haystack: list[int], needle: list[int]) -> bool:
    if not needle or len(needle) > len(haystack):
        return False
    m = len(needle)
    return any(haystack[i:i + m] == needle for i in range(len(haystack) - m + 1))


def prepare_offline_release_artifacts(model_dir: Path, store_dir: Path, release_manifest_path: Path) -> tuple[dict, dict]:
    """Build & 100% reconcile the unified `MoEModelCommitment` in an isolated subprocess BEFORE starting the server,
    persisting `0700/0600` operator `store_dir/{model_commitment_v3.pkl,serving_v3.json,operator_reconciliation.json}`
    and zero-fingerprint offline `client_release_manifest.json` (`ONLY` `release_channel` + `approved_model_id_hex`)."""
    code = f"""
import json, os, pickle, secrets, sys, time
from pathlib import Path
for p in ({json.dumps(str(REPO_ROOT))}, {json.dumps(str(REPO_ROOT / "prover"))}, {json.dumps(str(REPO_ROOT / "serve"))}, {json.dumps(str(REPO_ROOT / "integrations" / "vllm"))}):
    if p not in sys.path:
        sys.path.insert(0, p)
from transformers import AutoTokenizer
from prover.fpn_prover.backend import field_gpu as FG
from prover.fpn_prover.runtime import full_model_commit as FMC

mdir = Path({json.dumps(str(model_dir))})
sdir = Path({json.dumps(str(store_dir))})
rman = Path({json.dumps(str(release_manifest_path))})
sdir.mkdir(parents=True, exist_ok=True, mode=0o700)
os.chmod(sdir, 0o700)

def _w0600(p: Path, b: bytes):
    tmp = p.parent / f".{{p.name}}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(b)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)

def _pickle0600(p: Path, obj):
    tmp = p.parent / f".{{p.name}}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, p)

tok = AutoTokenizer.from_pretrained(str(mdir))
hf_cfg = json.loads((mdir / "config.json").read_text())
eos_id = hf_cfg["eos_token_id"][0] if isinstance(hf_cfg["eos_token_id"], list) else int(hf_cfg["eos_token_id"])
tool_end_id = 151658
sys_tokens = [int(x) for x in tok.encode("You are a helpful, accurate AI assistant.", add_special_tokens=False)[:24]]

B_gpu = FG.GpuBackend()
from prover.fpn_prover.runtime import profile as PROFILE
menv = PROFILE.public_menv()
t0 = time.perf_counter()
mc = FMC.MoEModelCommitment.build_from_safetensors(
    mdir, menv, max_layers=64, max_rope_pos=256, sys_tokens=sys_tokens, tool_end_id=tool_end_id,
    think_end_id=151668, priv_max_cot=128, B=B_gpu,
)
t_build = time.perf_counter() - t0
rec_manifest = mc.verify_leaf_manifest_against_safetensors(mdir, B=B_gpu)

from integrations.vllm.fpn_vllm_server import make_serving_model_header
_pickle0600(sdir / "model_commitment_v3.pkl", mc)
_pickle0600(sdir / "serving_model_header_v3.pkl", make_serving_model_header(mc))
wrap_key = secrets.token_bytes(32)
_w0600(sdir / "serving_v3.json", (json.dumps({{
    "model_id_hex": mc.model_id_bytes.hex(),
    "wrap_key_hex": wrap_key.hex(),
    "sys_tokens": sys_tokens,
}}, indent=2) + "\\n").encode("utf-8"))

op_doc = {{
    "model_name": mdir.name,
    "approved_model_id_hex": mc.model_id_bytes.hex(),
    "native_ckpt_digest_fp2": list(mc.geom.native_ckpt_digest_fp2),
    "commit_build_s": round(t_build, 3),
    **rec_manifest,
}}
_w0600(sdir / "operator_reconciliation.json", (json.dumps(op_doc, indent=2) + "\\n").encode("utf-8"))

client_rel_doc = {{
    "release_channel": "fpn-v3-prod",
    "approved_model_id_hex": mc.model_id_bytes.hex(),
}}
rman.write_text(json.dumps(client_rel_doc, indent=2) + "\\n")
print("FPN_REL_JSON:" + json.dumps({{"client_manifest": client_rel_doc, "operator_reconciliation": op_doc}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800, env=_GPU_CHILD_ENV)
    if proc.returncode != 0:
        raise RuntimeError(f"Offline release build failed:\n{proc.stdout[-1500:]}\n{proc.stderr[-1500:]}")
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("FPN_REL_JSON:"):
            both = json.loads(ln[len("FPN_REL_JSON:"):])
            return both["client_manifest"], both["operator_reconciliation"]
    raise RuntimeError("Missing FPN_REL_JSON")


def run_throughput_worker(mode: str, model_dir: Path, store_dir: Path, n_reqs: int = 8, gen_toks: int = 128) -> dict:
    """Measure isolated subprocess throughput for `stock_r32`, `fpn_capture_cudagraph`, or `fpn_full_online_cpre`."""
    code = f"""
import json, os, pickle, secrets, sys, time
from pathlib import Path
os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")
import torch
for p in ({json.dumps(str(REPO_ROOT))}, {json.dumps(str(REPO_ROOT / "prover"))}, {json.dumps(str(REPO_ROOT / "serve"))}):
    if p not in sys.path:
        sys.path.insert(0, p)

torch.backends.cuda.matmul.allow_tf32 = False
if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
    torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt

mode = {json.dumps(mode)}
model_dir = {json.dumps(str(model_dir))}
store_dir = Path({json.dumps(str(store_dir))})
n_reqs = {int(n_reqs)}
gen_toks = {int(gen_toks)}

hdr_p = store_dir / "serving_model_header_v3.pkl"
with open(hdr_p if hdr_p.exists() else (store_dir / "model_commitment_v3.pkl"), "rb") as f:
    mc = pickle.load(f)

tok = AutoTokenizer.from_pretrained(model_dir)
prompts = [
    list(mc.sys_tokens) + tok.encode(f"Question {{i}}: Compute {{10 + i}} * {{3 + i}} step by step and state the product.", add_special_tokens=False)
    for i in range(n_reqs)
]

if mode != "stock_r32":
    from fpn_serve.engines.vllm import capture_plugin as CP
    CP.configure_capture(CP.CaptureConfig(
        tier=CP.CaptureTier.FULL_NO_KV,
        capture_norm_outputs=False,
        capture_act=True,
        ring_mib=2560,
        page_store_mib=6144,
        copy_workers=8,
        max_batched_tokens=512,
        enforce_tier_ring_cap=False,
    ))
    llm = LLM(
        model=model_dir, load_format="fpn_capture", enforce_eager=False, dtype="bfloat16",
        gpu_memory_utilization=0.25, max_model_len=256, block_size=16,
        enable_prefix_caching=True, max_num_seqs=max(8, n_reqs), max_num_batched_tokens=512,
        compilation_config={{"mode": 3, "backend": "eager", "custom_ops": ["all"], "cudagraph_mode": "FULL_AND_PIECEWISE"}},
    )
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    CP.install_runner(worker)
    sess = CP.get_session()
else:
    llm = LLM(
        model=model_dir, enforce_eager=False, dtype="bfloat16",
        gpu_memory_utilization=0.25, max_model_len=256, block_size=16,
        enable_prefix_caching=True, max_num_seqs=max(8, n_reqs), max_num_batched_tokens=512,
        compilation_config={{"mode": 3, "backend": "eager", "custom_ops": ["all"], "cudagraph_mode": "FULL_AND_PIECEWISE"}},
    )
    sess = None

if mode == "fpn_full_online_cpre":
    import threading
    from integrations.vllm.fpn_vllm_server import TraceCommitBatcher
    from prover.fpn_prover.backend import field_gpu as FG
    from prover.fpn_prover.runtime import full_model_commit as FMC, full_trace_commit as FTC
    from prover.fpn_prover.runtime import pagestore_bridge as PSB, state_seal as SS
    B_gpu = FG.GpuBackend()
    from prover.fpn_prover.runtime import unified_weights as UW
    proj = UW.VllmResidentWeights.from_vllm_worker(worker)
    env = __import__('prover.fpn_prover.runtime.profile', fromlist=['x']).public_env()
    commit_batcher = TraceCommitBatcher(sess.layout, env, mc, proj, B_gpu, threading.Lock())
    commit_batcher.start()
    seal_key = secrets.token_bytes(32)
    aw_bench_dir = store_dir / "bench_awaiting_tmp"
    aw_bench_dir.mkdir(parents=True, exist_ok=True)

w_prompts = [
    list(mc.sys_tokens) + tok.encode(f"Warmup {{i}}: Compute {{20 + i}} * {{5 + i}} step by step and state the product.", add_special_tokens=False)
    for i in range(n_reqs)
]
sp = SamplingParams(n=1, temperature=0.0, max_tokens=gen_toks, ignore_eos=True, detokenize=False)
w_outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in w_prompts], sp, use_tqdm=False)
bit_exact_verified = False
if sess is not None:
    w_set = sess.settle(30.0)
    if mode == "fpn_full_online_cpre":
        import concurrent.futures as _wcf
        w_seeds = [secrets.token_bytes(32) for _ in range(len(w_outs))]
        w_handles = []
        w_fwds = []
        w_gens = []
        for j in range(len(w_outs)):
            mj = [cid for cid in w_set if cid == w_outs[j].request_id or cid.rsplit("-", 1)[0] == w_outs[j].request_id][0]
            hj = sess.store.handle(mj)
            gj = [int(x) for x in w_outs[j].outputs[0].token_ids]
            w_handles.append(hj)
            w_fwds.append((w_prompts[j] + gj)[:hj.n_tokens])
            w_gens.append(gj)
        with _wcf.ThreadPoolExecutor(max_workers=len(w_outs)) as _wp:
            b_res = list(_wp.map(lambda j: commit_batcher.submit(w_handles[j], w_fwds[j], len(w_prompts[j]), w_gens[j], w_seeds[j]), range(len(w_outs))))
        for j in range(len(w_outs)):
            unpj = PSB.unpack_pagestore_raw_u16(w_handles[j], sess.layout, w_fwds[j], keep_numpy_copy=True)
            tcfj = PSB.build_unified_trace_from_pagestore(
                unpj.raw_u16_mat, sess.layout, env, mc, proj, n_prompt=len(w_prompts[j]), gen_tokens=w_gens[j],
                salt_seed=w_seeds[j], root_only=False, B=B_gpu,
            )
            if b_res[j][0] != tcfj.trace_root:
                raise RuntimeError(f"Batched GPU trace_root mismatch at {{j}}: {{b_res[j][0]}} != {{tcfj.trace_root}}")
        # `root_only=False` (`Poseidon2Tree.build`) calls `free_all_blocks()` at exit; re-warm `commit_batcher` pool once before timing!
        with _wcf.ThreadPoolExecutor(max_workers=len(w_outs)) as _wp2:
            list(_wp2.map(lambda j: commit_batcher.submit(w_handles[j], w_fwds[j], len(w_prompts[j]), w_gens[j], w_seeds[j]), range(len(w_outs))))
        bit_exact_verified = True
    sess.forget(list(w_set))
torch.cuda.synchronize()

t0 = time.perf_counter()
outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in prompts], sp, use_tqdm=False)
if sess is not None:
    settled = sess.settle(30.0)
receipt_sizes = []
if mode == "fpn_full_online_cpre":
    import concurrent.futures as _cf
    sys_len = len(mc.sys_tokens)
    b_items = []
    gids_all = []
    pid_list = [secrets.token_hex(16) for _ in range(len(outs))]
    st_metas = []
    for idx_r, o in enumerate(outs):
        rid = o.request_id
        m_ids = [cid for cid in settled if cid == rid or cid.rsplit("-", 1)[0] == rid]
        h = sess.store.handle(m_ids[0])
        gids = [int(x) for x in o.outputs[0].token_ids]
        gids_all.append(gids)
        req_only = prompts[idx_r][sys_len:]
        req_dig = FTC.hash_token_seq(req_only)
        vis_dig = FTC.hash_token_seq(gids)
        rd2 = (int.from_bytes(req_dig[0:8], "little") % FMC.P, int.from_bytes(req_dig[8:16], "little") % FMC.P)
        vd2 = (int.from_bytes(vis_dig[0:8], "little") % FMC.P, int.from_bytes(vis_dig[8:16], "little") % FMC.P)
        st_metas.append((req_only, {{
            "st_prev_fp4": (0, 0, 0, 0), "dfa_root": (0, 0, 0, 0), "rd2": rd2, "vd2": vd2,
            "n_req": len(req_only), "n_vis": len(gids), "finish_reason": 1, "max_tokens": gen_toks,
            "temp_sc": 0, "topp_sc": 1048576, "dfa_active": 0, "next_hist": req_only + gids,
        }}))
        b_items.append((h, (prompts[idx_r] + gids)[:h.n_tokens], len(prompts[idx_r]), gids, aw_bench_dir / f"{{pid_list[idx_r]}}.u16"))

    with _cf.ThreadPoolExecutor(max_workers=len(b_items)) as _cpool:
        batch_roots = list(
            _cpool.map(
                lambda idx_r: commit_batcher.submit(
                    b_items[idx_r][0], b_items[idx_r][1], b_items[idx_r][2], b_items[idx_r][3],
                    st_meta=st_metas[idx_r][1], u16_path=None,
                ),
                range(len(b_items)),
            )
        )

    def _persist_one(idx_r: int) -> int:
        tr_fp4, s_seed, st_new, nst_w = batch_roots[idx_r]
        h_r, fwd_r, n_p_r, gids, _ = b_items[idx_r]
        n_exec_r = n_p_r + max(0, len(gids) - 1)
        req_only = st_metas[idx_r][0]
        stmt = FTC.FullInferenceStatement(
            challenge_mode=1, model_id=mc.model_id, trace_root=tr_fp4, dfa_root=(0, 0, 0, 0),
            st_prev=bytes(32), st_new=FTC.FullInferenceStatement._root_bytes(st_new),
            nonce_c=bytes(16), nonce_s=secrets.token_bytes(16),
            req_tokens=req_only, vis_tokens=gids, finish_reason=1, max_tokens=gen_toks,
            temperature_scaled=0, top_p_scaled=1048576, dfa_active=0, dfa_init_state=0, c_ext=bytes(32),
        )
        _blob = SS.seal_multiturn_state(
            seal_key, model_id_bytes=mc.model_id_bytes, st_new_bytes=stmt.st_new,
            turn=1, history_tokens=req_only + gids, st_anchor_words=nst_w,
        )
        if len(_blob) != SS.STATE_BLOB_FIXED_BYTES:
            raise RuntimeError(f"Unexpected state_blob size {{len(_blob)}}")
        pid_b = pid_list[idx_r]
        rec = SS.build_online_receipt(proof_id=pid_b, stmt=stmt)
        rec_b = len(json.dumps(rec, separators=(",", ":")).encode("utf-8"))
        with open(aw_bench_dir / f"{{pid_b}}.pkl", "wb") as f_aw:
            pickle.dump({{
                "v": 3, "proof_id": pid_b,
                "stmt_pre": stmt, "c_pre_hex": rec["c_pre"],
                "full_forwarded_tokens": fwd_r, "forwarded_tokens": fwd_r[:n_exec_r], "salt_seed": s_seed,
            }}, f_aw, protocol=pickle.HIGHEST_PROTOCOL)
            f_aw.flush()
            os.fsync(f_aw.fileno())
        return rec_b

    with _cf.ThreadPoolExecutor(max_workers=8) as _pool:
        receipt_sizes = list(_pool.map(_persist_one, range(len(outs))))
if sess is not None:
    sess.forget(list(settled))
torch.cuda.synchronize()
dt = time.perf_counter() - t0
if mode == "fpn_full_online_cpre":
    import shutil as _sh
    _sh.rmtree(aw_bench_dir, ignore_errors=True)
tot_gen = sum(len(o.outputs[0].token_ids) for o in outs)
print("FPN_BENCH_JSON:" + json.dumps({{
    "mode": mode, "n_reqs": n_reqs, "total_gen_tokens": tot_gen,
    "elapsed_s": round(dt, 4), "gen_tok_per_s": round(tot_gen / dt, 2),
    "max_receipt_bytes": max(receipt_sizes) if receipt_sizes else 0,
    "gpu_fast_root_bit_exact_verified": bit_exact_verified,
}}))
"""
    proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=1800, env=_GPU_CHILD_ENV)
    if proc.returncode != 0:
        raise RuntimeError(f"Throughput worker {mode} failed:\nstdout={proc.stdout[-1500:]}\nstderr={proc.stderr[-1500:]}")
    for line in reversed(proc.stdout.splitlines()):
        if line.startswith("FPN_BENCH_JSON:"):
            return json.loads(line[len("FPN_BENCH_JSON:"):])
    raise RuntimeError(f"Missing FPN_BENCH_JSON in {mode} output")


class ZeroTrustClient:
    """Strict Zero-Trust Client instantiated strictly from an offline release manifest BEFORE contacting
    any server — NEVER trusts server-supplied circuit_root, desc_file, model_id, st_prev, req_tokens, or dfa_root!"""

    def __init__(
        self,
        *,
        env: FTC.FullInferenceEnvelope,
        release_manifest: dict,
        tok,
        rust_bin: Path,
    ):
        _require(
            set(release_manifest.keys()) == {"release_channel", "approved_model_id_hex"},
            f"Client release manifest leaked extra fingerprinting fields: {sorted(release_manifest.keys())}",
        )
        self.env = env
        self.release_channel = str(release_manifest["release_channel"])
        self.pinned_model_id_hex = str(release_manifest["approved_model_id_hex"])
        self.pinned_model_id = FTC.FullInferenceStatement._bytes32_to_fp4(bytes.fromhex(self.pinned_model_id_hex))
        self.default_dfa_root = (0, 0, 0, 0)
        self.tok = tok
        self.rust_bin = rust_bin
        self.daemon_proc = None
        self.daemon_log_path: Path | None = None
        print("[C2 Client] Compiling canonical CircuitDesc & circuit_root 100% locally from public envelope...", flush=True)
        t0 = time.perf_counter()
        self.desc_bytes, self.circuit_root = LV3.compile_llm_v3_descriptor_and_root(env)
        print(
            f"[C2 Client] Offline-pinned model_id={self.pinned_model_id_hex[:16]}... "
            f"circuit_root={self.circuit_root.hex()[:16]}... ({len(self.desc_bytes):,} B) in {time.perf_counter() - t0:.2f}s",
            flush=True,
        )

    def verify_wire_hygiene(self, resp: dict, *, expect_stateful: bool) -> int:
        leaked = FORBIDDEN_PUBLIC_HTTP_KEYS & set(resp.keys())
        _require(not leaked, f"Public HTTP response leaked internal telemetry keys: {leaked}")
        _require(
            resp.get("model") == self.release_channel,
            f"Public HTTP response model={resp.get('model')!r} != public release_channel={self.release_channel!r}!",
        )
        fpn_ext = {k: v for k, v in resp.items() if k.startswith("fpn_")}
        if not expect_stateful:
            _require("fpn_state_blob" not in resp, "Stateless response unexpectedly included fpn_state_blob!")
            ext_bytes = len(json.dumps(fpn_ext, separators=(",", ":")).encode("utf-8"))
            _require(ext_bytes <= 1024, f"Stateless fpn_* wire extension {ext_bytes} B > 1024 B gate!")
            return ext_bytes
        raw_sb = str(resp.get("fpn_state_blob", ""))
        _require(0 < len(raw_sb) <= 16384, f"Stateful fpn_state_blob wire length {len(raw_sb)} B > 16 KiB gate!")
        decoded = base64.b64decode(raw_sb, validate=True)
        _require(len(decoded) == SS.STATE_BLOB_FIXED_BYTES == 8192, f"Decoded state_blob {len(decoded)} B != 8192 B!")
        return len(raw_sb)

    def reconstruct_stmt_strict(
        self,
        resp: dict,
        *,
        expected_req_tokens: list[int],
        expected_st_prev: bytes,
        expected_dfa_root: tuple[int, int, int, int],
        expected_dfa_active: int,
        expected_nonce_c_hex: str,
        expected_max_tokens: int,
        expected_c_ext: bytes,
        temperature: float = 0.0,
        top_p: float = 1.0,
        request_body: dict | None = None,
    ) -> FTC.FullInferenceStatement:
        rec = resp["fpn_receipt"]
        choice = resp["choices"][0]
        vis_ids = [int(x) for x in choice["token_ids"]]
        fin_str = choice["finish_reason"]
        _require(fin_str in FINISH_STR_TO_CODE, f"Unexpected finish_reason {fin_str!r}")
        fin_code = FINISH_STR_TO_CODE[fin_str]
        if expected_dfa_active != 0 or expected_dfa_root != (0, 0, 0, 0):
            _require(
                request_body is not None,
                "ZeroTrustClient requires trusted request_body whenever expected_dfa_active != 0 or expected_dfa_root != 0!",
            )
        if request_body is not None:
            pol = JD.extract_strict_policy_from_request(request_body)
            if pol is None:
                _require(expected_dfa_active == 0 and expected_dfa_root == (0, 0, 0, 0), "Unexpected active DFA for unconstrained request!")
            else:
                _require(expected_dfa_active == 1 and expected_dfa_root != (0, 0, 0, 0), "Missing active non-zero dfa_root for strict request!")
                if pol[3] == "strict_tools":
                    _require(fin_str == "tool_use" and fin_code == 2, f"Strict function tool request requires finish_reason='tool_use', got {fin_str!r}!")
                else:
                    _require(fin_code != 1 and bool(vis_ids), f"Strict JSON Schema request cannot accept truncated finish_reason={fin_str!r}!")
        expected_txt = self.tok.decode(vis_ids, skip_special_tokens=False) if vis_ids else ""
        if fin_str == "tool_use":
            tcalls = choice["message"].get("tool_calls")
            _require(isinstance(tcalls, list) and len(tcalls) == 1, "tool_use must carry exactly 1 tool_calls entry!")
            tc0 = tcalls[0]
            _require(
                isinstance(tc0, dict)
                and set(tc0.keys()) <= {"id", "type", "function"}
                and tc0.get("type") == "function",
                "unexpected tool_calls[0] envelope!",
            )
            fn0 = tc0.get("function")
            _require(
                isinstance(fn0, dict) and set(fn0.keys()) == {"raw"} and fn0.get("raw") == expected_txt,
                "tool_calls[0].function.raw != decoded vis_tokens!",
            )
            _require(choice["message"].get("content") == expected_txt, "tool_use message.content != decoded vis_tokens!")
        else:
            _require("tool_calls" not in choice["message"], "non-tool_use response unexpectedly carried tool_calls!")
            _require(choice["message"]["content"] == expected_txt, "Visible text != decoded token_ids!")
        return FTC.FullInferenceStatement(
            challenge_mode=1,
            model_id=self.pinned_model_id,
            trace_root=FTC.FullInferenceStatement._bytes32_to_fp4(bytes.fromhex(rec["trace_root"])),
            dfa_root=expected_dfa_root,
            st_prev=bytes(expected_st_prev),
            st_new=bytes.fromhex(rec["st_new"]),
            nonce_c=bytes.fromhex(expected_nonce_c_hex)[:16].ljust(16, b"\x00"),
            nonce_s=bytes.fromhex(rec["nonce_s"]),
            req_tokens=[int(x) for x in expected_req_tokens],
            vis_tokens=vis_ids,
            finish_reason=fin_code,
            max_tokens=int(expected_max_tokens),
            temperature_scaled=int(round(temperature * 65536.0)),
            top_p_scaled=int(round(top_p * 1048576.0)),
            dfa_active=int(expected_dfa_active),
            dfa_init_state=0,
            c_ext=bytes(expected_c_ext),
        )

    def challenge_and_verify(
        self,
        base_url: str,
        resp: dict,
        *,
        case_name: str,
        expected_req_tokens: list[int],
        expected_st_prev: bytes,
        expected_nonce_c_hex: str,
        expected_max_tokens: int,
        expected_temperature: float = 0.0,
        expected_top_p: float = 1.0,
        expected_dfa_root: tuple[int, int, int, int] | None = None,
        expected_dfa_active: int | None = None,
        request_body: dict | None = None,
        expect_stateful: bool = False,
        timeout_s: float = 900.0,
    ) -> tuple[dict, bytes, FTC.FullInferenceStatement]:
        wire_ext_b = self.verify_wire_hygiene(resp, expect_stateful=expect_stateful)
        rec = resp["fpn_receipt"]
        rec_bytes = json.dumps(rec, separators=(",", ":")).encode("utf-8")
        _require(len(rec_bytes) <= 1024, f"Online receipt {len(rec_bytes)} B > 1 KiB ceiling!")
        _require("eos_id" not in rec and "n_reason" not in rec and "n_cot" not in rec, "Receipt leaked stop/cot metadata!")

        dfa_r = self.default_dfa_root if expected_dfa_root is None else expected_dfa_root
        dfa_act = 0 if expected_dfa_active is None else int(expected_dfa_active)

        # Step 1: Reconstruct pre-challenge statement strictly from CLIENT-PINNED anchors & verify `c_pre`!
        stmt_pre = self.reconstruct_stmt_strict(
            resp,
            expected_req_tokens=expected_req_tokens,
            expected_st_prev=expected_st_prev,
            expected_dfa_root=dfa_r,
            expected_dfa_active=dfa_act,
            expected_nonce_c_hex=expected_nonce_c_hex,
            expected_max_tokens=expected_max_tokens,
            expected_c_ext=bytes(32),
            temperature=expected_temperature,
            top_p=expected_top_p,
            request_body=request_body,
        )
        c_pre_hex = stmt_pre.c_pre().hex()
        _require(
            c_pre_hex == rec["c_pre"],
            f"Zero-trust client C_pre mismatch (unapproved model_id or tampered statement)! client={c_pre_hex} vs server={rec['c_pre']}",
        )

        pid = rec["proof_id"]
        # Step 2: ONLY AFTER `c_pre` is pinned locally, sample fresh 256-bit `c_ext` and submit!
        fresh_c_ext = secrets.token_bytes(32)
        ch_code, ch_doc = _http_json(
            "POST", f"{base_url}/v1/proofs/{pid}/challenge",
            {"c_pre": c_pre_hex, "c_ext": fresh_c_ext.hex()},
        )
        _require(ch_code == 202 and ch_doc.get("status") == "queued", f"Challenge POST failed ({ch_code}): {ch_doc}")

        stmt_cli = copy.deepcopy(stmt_pre)
        stmt_cli.c_ext = fresh_c_ext

        # Step 3: Poll proof container & verify strictly against CLIENT'S OWN `desc_bytes` & `circuit_root`!
        deadline = time.time() + timeout_s
        while time.time() < deadline:
            if self.daemon_proc is not None and self.daemon_proc.poll() is not None:
                dlog = self.daemon_log_path.read_text()[-2000:] if self.daemon_log_path and self.daemon_log_path.exists() else ""
                raise RuntimeError(f"prover_daemon exited unexpectedly (rc={self.daemon_proc.returncode}):\n{dlog}")
            code, prf_bytes, _hdrs = _http_bytes(f"{base_url}/v1/proofs/{pid}")
            if code == 200:
                _, meta = _http_json("GET", f"{base_url}/v1/proofs/{pid}/bundle_meta")
                _require("prove_s" not in meta, f"Public bundle_meta leaked prove_s timing: {meta}")

                class _ArtView:
                    pass

                av = _ArtView()
                av.container = prf_bytes
                av.desc = self.desc_bytes
                av.circuit_root = self.circuit_root

                ok_both, msg_dual, rs_ms, py_ms = LV3.verify_llm_v3_dual(
                    av, stmt_cli,
                    expected_desc=self.desc_bytes,
                    expected_circuit_root=self.circuit_root,
                    expected_c_pre=bytes.fromhex(c_pre_hex),
                    expected_c_ext=fresh_c_ext,
                    rust_bin=self.rust_bin,
                )
                ok_wasm, wasm_ms, wasm_msg = _verify_wasm(av, stmt_cli)
                _require(ok_both and ok_wasm, f"{case_name} Tri-Verifier failed: dual={msg_dual}, wasm={wasm_msg}")
                assert_tri_verifier_under_3s(case_name, rs_ms, wasm_ms, py_ms)
                return {
                    "proof_id": pid,
                    "receipt_bytes": len(rec_bytes),
                    "wire_extension_bytes": wire_ext_b,
                    "proof_bytes": len(prf_bytes),
                    "circuit_root_hex": self.circuit_root.hex(),
                    "rust_verified": True, "python_verified": True, "wasm_verified": True,
                    "rust_ms": round(rs_ms, 2), "python_ms": round(py_ms, 2), "wasm_ms": round(wasm_ms, 2),
                }, prf_bytes, stmt_cli
            if code == 409:
                raise RuntimeError(f"Proof {pid} withheld by daemon: {prf_bytes.decode('utf-8', errors='replace')}")
            time.sleep(1.0)
        raise TimeoutError(f"Timed out waiting for proof {pid}")


def main():
    from transformers import AutoTokenizer

    ap = argparse.ArgumentParser()
    model_root = Path(os.environ.get("FPN_MODEL_ROOT", "./models"))
    work_root = Path(os.environ.get("FPN_WORK_ROOT", tempfile.gettempdir()))
    ap.add_argument("--model", type=Path, default=model_root / "Qwen3-4B")
    ap.add_argument("--work-dir", type=Path, default=work_root / "fpn-c2-live")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks" / "prover" / "results" / "c2_live_vllm_closed_loop_rtx6000d.json")
    args = ap.parse_args()

    if args.work_dir.exists():
        shutil.rmtree(args.work_dir)
    args.work_dir.mkdir(parents=True, exist_ok=True)
    store_dir = args.work_dir / "store"
    spool_dir = args.work_dir / "spool"
    release_manifest_path = args.work_dir / "client_release_manifest.json"
    rust_bin = REPO_ROOT / "core" / "target" / "release" / "fpn-verify"
    _require(rust_bin.exists(), f"Missing {rust_bin}")

    # =========================================================================
    # Step 0: Offline Release-Channel Pinning BEFORE Starting Server (`R2-#1` & `R2-#7`)
    # =========================================================================
    print(f"[C2] Building offline release manifest & 100% value+Merkle checkpoint commitment for {args.model.name}...", flush=True)
    release_manifest, operator_reconciliation = prepare_offline_release_artifacts(args.model, store_dir, release_manifest_path)
    _require(stat.S_IMODE(store_dir.stat().st_mode) == 0o700, f"store_dir mode != 0o700: {oct(store_dir.stat().st_mode)}")
    _require(stat.S_IMODE((store_dir / "serving_v3.json").stat().st_mode) == 0o600, "serving_v3.json mode != 0o600")
    _require(stat.S_IMODE((store_dir / "operator_reconciliation.json").stat().st_mode) == 0o600, "operator_reconciliation.json mode != 0o600")
    print(
        f"[C2] Offline release manifest ready: model_id={release_manifest['approved_model_id_hex'][:16]}... "
        f"reconciled={operator_reconciliation['value_verified_scalars']:,} scalars",
        flush=True,
    )

    tok = AutoTokenizer.from_pretrained(str(args.model))
    hf_cfg_local = json.loads((args.model / "config.json").read_text())
    eos_id = hf_cfg_local["eos_token_id"][0] if isinstance(hf_cfg_local["eos_token_id"], list) else int(hf_cfg_local["eos_token_id"])
    tool_end_id = 151658
    cli_env = __import__('prover.fpn_prover.runtime.profile', fromlist=['x']).public_env()
    # Instantiate ZeroTrustClient STRICTLY from offline zero-fingerprint `release_manifest` BEFORE server starts!
    client = ZeroTrustClient(
        env=cli_env, release_manifest=json.loads(release_manifest_path.read_text()), tok=tok, rust_bin=rust_bin,
    )

    def _audit_server_side_stop_privacy(resp: dict, stmt_cli: FTC.FullInferenceStatement) -> float:
        vis_ids = [int(x) for x in resp["choices"][0]["token_ids"]]
        _require(eos_id not in vis_ids and tool_end_id not in vis_ids, "stop token leaked in HTTP token_ids!")
        pv_cli, ps_cli = VR2.decode_public_inputs(stmt_cli.public_inputs_bytes())
        _require(eos_id not in pv_cli and eos_id not in ps_cli[1], "eos_id leaked in pub.bin!")
        _require(tool_end_id not in pv_cli and tool_end_id not in ps_cli[1], "tool_end_id leaked in pub.bin!")
        pid = resp["fpn_receipt"]["proof_id"]
        ready_meta = json.loads((spool_dir / "ready" / f"{pid}.json").read_text())
        return float(ready_meta["prove_s"])

    gpu_name = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], text=True
    ).splitlines()[0].strip()
    results: dict = {
        "milestone": "C2",
        "security_tier": "v3.0-live-vllm-cudagraph-postcommit-zerotrust",
        "machine": os.environ.get("FPN_MACHINE_LABEL", "rtx6000d-host"),
        "gpu": gpu_name,
        "git_rev": _git_rev(),
        "model": args.model.name,
        "verifier_gate_ms": VERIFIER_GATE_MS,
        "client_release_manifest": release_manifest,
        "operator_reconciliation": operator_reconciliation,
        "throughput_bench": {},
        "live_api_scenarios": {},
        "protocol_security_checks": {},
    }

    # =========================================================================
    # Step 1 (`R2-#9`): Isolated Subprocess Throughput Retention (`>= 50%` of `stock_r32`!)
    # =========================================================================
    print("[C2] Running isolated FULL CUDA-Graph throughput benchmark (stock_r32 vs capture vs online C_pre)...", flush=True)
    for m_name in ("stock_r32", "fpn_capture_cudagraph", "fpn_full_online_cpre"):
        r_m = run_throughput_worker(m_name, args.model, store_dir, n_reqs=8, gen_toks=128)
        results["throughput_bench"][m_name] = r_m
        print(f"[C2] Throughput {m_name}: {r_m['gen_tok_per_s']} tok/s ({r_m['elapsed_s']}s)", flush=True)
    os.sync()
    base_tps = results["throughput_bench"]["stock_r32"]["gen_tok_per_s"]
    cap_tps = results["throughput_bench"]["fpn_capture_cudagraph"]["gen_tok_per_s"]
    full_tps = results["throughput_bench"]["fpn_full_online_cpre"]["gen_tok_per_s"]
    full_ret_pct = round((full_tps / base_tps) * 100.0, 2)
    slowdown_overhead_pct = round((base_tps / full_tps - 1.0) * 100.0, 2)
    _require(
        full_tps >= 0.50 * base_tps and slowdown_overhead_pct <= 100.0,
        f"Online worker throughput retention {full_ret_pct}% (< 50% gate, slowdown {slowdown_overhead_pct}% > 100%)!",
    )

    port = _free_port()
    base_url = f"http://127.0.0.1:{port}"
    srv_log_f = open(args.work_dir / "server.log", "w")
    dmn_log_f = open(args.work_dir / "daemon.log", "w")

    srv_cmd = [
        sys.executable, "-u", str(REPO_ROOT / "integrations" / "vllm" / "fpn_vllm_server.py"),
        "--model", str(args.model),
        "--store", str(store_dir),
        "--spool", str(spool_dir),
        "--release-channel", str(release_manifest["release_channel"]),
        "--port", str(port),
        "--ring-mib", "2560",
        "--max-batched-tokens", "512",
        "--gpu-memory-utilization", "0.22",
        "--max-model-len", "256",
        "--tok-bits", "9",
        "--trace-tree-depth", "22",
        "--dfa-tree-depth", "26",
        "--dfa-state-bits", "8",
        "--max-dfa-vis", "32",
        "--hist-blocks", "48",
        "--priv-max-cot", "128",
        # the client challenges / verifies the concurrent requests one after another (~500 s per P256 proof), so the
        # last one must outlive the default 600 s challenge window
        "--awaiting-ttl-s", "3600",
    ]
    srv_proc = subprocess.Popen(
        srv_cmd,
        stdout=srv_log_f,
        stderr=subprocess.STDOUT,
        text=True,
        env=_GPU_CHILD_ENV,
    )
    dmn_proc = None
    try:
        print(f"[C2] Waiting for live HTTP fpn_vllm_server (FULL CUDA Graph) on {base_url}...", flush=True)
        t_wait0 = time.time()
        ready = False
        while time.time() - t_wait0 < 360.0:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Server exited early! Log:\n{(args.work_dir / 'server.log').read_text()[-2000:]}")
            try:
                st_c, h_doc = _http_json("GET", f"{base_url}/health", timeout=3.0)
                if st_c == 200 and h_doc.get("ok"):
                    ready = True
                    break
            except Exception:
                pass
            time.sleep(1.5)
        _require(ready, f"Server failed to become healthy:\n{(args.work_dir / 'server.log').read_text()[-2000:]}")
        _, minfo = _http_json("GET", f"{base_url}/v1/fpn/model")
        _require(minfo["cudagraph"] is True, "Server cudagraph is False!")
        _require(minfo["model_id"] == client.pinned_model_id_hex, "Server model_id != offline release manifest!")
        _require(
            minfo.get("release_channel") == client.release_channel and args.model.name not in json.dumps(minfo),
            f"Server /v1/fpn/model leaked checkpoint basename or wrong release_channel: {minfo}",
        )
        print(f"[C2] Live server healthy & matched offline release manifest: {minfo}", flush=True)

        # --- Live Deployed HTTP Server Concurrent Throughput Measurement (`8 x 128` tokens over real TCP/HTTP, matching `stock_r32` prompts!) ---
        import http.client
        tp_prompt_toks = [
            tok.encode(f"Question {i}: Compute {10 + i} * {3 + i} step by step and state the product.", add_special_tokens=False)
            for i in range(8)
        ]
        wp_prompt_toks = [
            tok.encode(f"Warmup {i}: Compute {20 + i} * {5 + i} step by step and state the product.", add_special_tokens=False)
            for i in range(8)
        ]
        wp_prompt_toks_2 = [
            tok.encode(f"WarmupB {i}: Compute {30 + i} * {7 + i} step by step and state the product.", add_special_tokens=False)
            for i in range(8)
        ]
        wp_prompt_toks_3 = [
            tok.encode(f"WarmupC {i}: Compute {40 + i} * {9 + i} step by step and state the product.", add_special_tokens=False)
            for i in range(8)
        ]
        conns = [http.client.HTTPConnection("127.0.0.1", port, timeout=180.0) for _ in range(8)]
        for c_h in conns:
            c_h.connect()
            c_h.sock.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)

        def _http_tp_req(ptoks_list: list[list[int]], nonce_base: int, idx: int) -> dict:
            payload = json.dumps({
                "prompt_token_ids": ptoks_list[idx],
                "max_tokens": 128,
                "temperature": 0.0,
                "fpn": {"nonce": f"{nonce_base + idx:032x}", "thinking": False},
            }).encode("utf-8")
            c_h = conns[idx]
            c_h.request("POST", "/v1/chat/completions", body=payload, headers={"Content-Type": "application/json", "Connection": "keep-alive"})
            resp_h = c_h.getresponse()
            doc_tp = json.loads(resp_h.read().decode("utf-8"))
            _require(resp_h.status == 200 and doc_tp.get("fpn_provable") is True, f"Live HTTP throughput req failed: {resp_h.status} {doc_tp}")
            return doc_tp

        http_trials = []
        try:
            with concurrent.futures.ThreadPoolExecutor(max_workers=8) as tp_pool:
                list(tp_pool.map(lambda i: _http_tp_req(wp_prompt_toks, 8000, i), range(8)))
                list(tp_pool.map(lambda i: _http_tp_req(wp_prompt_toks_2, 8100, i), range(8)))
                list(tp_pool.map(lambda i: _http_tp_req(wp_prompt_toks_3, 8200, i), range(8)))
                for tr_i in range(3):
                    tr_prompts = [
                        tok.encode(f"Question {i + 10 * tr_i}: Compute {10 + i} * {3 + i} step by step and state the product.", add_special_tokens=False)
                        for i in range(8)
                    ]
                    t_http0 = time.perf_counter()
                    http_tp_resps = list(tp_pool.map(lambda i, _p=tr_prompts, _nb=9000 + 100 * tr_i: _http_tp_req(_p, _nb, i), range(8)))
                    dt_tr = time.perf_counter() - t_http0
                    tot_tr = sum(len(r["choices"][0]["token_ids"]) for r in http_tp_resps)
                    _require(tot_tr == 8 * 128, f"Expected 1024 generated tokens in live HTTP throughput batch, got {tot_tr}")
                    http_trials.append((dt_tr, tot_tr, round(tot_tr / dt_tr, 2)))
        finally:
            for c_h in conns:
                c_h.close()
        http_trials_sorted = sorted(http_trials, key=lambda x: x[2])
        dt_http, tot_http_gen, live_http_tps = http_trials_sorted[len(http_trials_sorted) // 2]
        http_ret_pct = round((live_http_tps / base_tps) * 100.0, 2)
        http_slowdown_overhead_pct = round((base_tps / live_http_tps - 1.0) * 100.0, 2)
        results["throughput_bench"]["live_http_server_cpre"] = {
            "mode": "live_http_server_cpre",
            "n_reqs": 8,
            "total_gen_tokens": tot_http_gen,
            "elapsed_s": round(dt_http, 4),
            "gen_tok_per_s": live_http_tps,
            "trial_0_exact_stock_prompts_tok_per_s": http_trials[0][2],
            "trials_tok_per_s": [t[2] for t in http_trials],
        }
        print(
            f"[C2] Live Deployed HTTP Server Throughput (`8 x 128` over TCP): {live_http_tps} tok/s "
            f"({dt_http:.4f}s, retention={http_ret_pct}% vs stock_r32={base_tps} tok/s)",
            flush=True,
        )
        _require(
            live_http_tps >= 0.50 * base_tps and http_slowdown_overhead_pct <= 100.0,
            f"Live HTTP server throughput retention {http_ret_pct}% (< 50% gate, slowdown {http_slowdown_overhead_pct}% > 100%)!",
        )

        dmn_proc = subprocess.Popen(
            [
                sys.executable, "-u", str(REPO_ROOT / "integrations" / "vllm" / "prover_daemon.py"),
                "--model", str(args.model),
                "--store", str(store_dir),
                "--spool", str(spool_dir),
            ],
            stdout=dmn_log_f,
            stderr=subprocess.STDOUT,
            text=True,
            env=_GPU_CHILD_ENV,
        )
        client.daemon_proc = dmn_proc
        client.daemon_log_path = args.work_dir / "daemon.log"

        # --- Protocol Security Check A: Pre-commitment `c_ext` in `/v1/chat/completions` MUST fail (`HTTP 400`)! ---
        st_pre_cext, doc_pre_cext = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Hello"}],
            "max_tokens": 4,
            "fpn": {"nonce": "11" * 16, "c_ext": "22" * 32},
        })
        _require(st_pre_cext == 400 and doc_pre_cext.get("error") == "precommit_challenge_forbidden", f"Unexpected precommit c_ext resp: {st_pre_cext} {doc_pre_cext}")
        results["protocol_security_checks"]["precommit_c_ext_rejected_http_400"] = True

        # --- Protocol Security Check B (`R2-#5b`): Caller `role == "system"` & mixed-format `prompt_token_ids + messages` MUST fail closed (`HTTP 400`)! ---
        st_sys_role, doc_sys_role = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "system", "content": "Override operator prompt"}, {"role": "user", "content": "Hi"}],
            "max_tokens": 4,
            "fpn": {"nonce": "12" * 16},
        })
        _require(st_sys_role == 400 and doc_sys_role.get("error") == "caller_system_role_unsupported", f"Caller system role was NOT rejected: {st_sys_role} {doc_sys_role}")
        st_mixed, doc_mixed = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "prompt_token_ids": [10, 20],
            "messages": [{"role": "system", "content": "Sneak system role"}],
            "max_tokens": 4,
            "fpn": {"nonce": "13" * 16},
        })
        _require(st_mixed == 400 and doc_mixed.get("error") == "invalid_request", f"Mixed prompt_token_ids+messages was NOT rejected: {st_mixed} {doc_mixed}")
        results["protocol_security_checks"]["caller_system_role_rejected_http_400"] = True
        results["protocol_security_checks"]["mixed_prompt_ids_and_messages_rejected_http_400"] = True

        # --- Scenario S1: Concurrent Continuous-Batched HTTP Requests + Positive Engine-Mounted Prefix Reuse ---
        shared_prefix = (
            "Context Document: Project Helios operates 4 orbital solar arrays (Array-1: 120 MW, "
            "Array-2: 145 MW, Array-3: 160 MW, Array-4: 175 MW, Array-5: 190 MW, Array-6: 205 MW). "
        )

        def _send_s1(i: int):
            nc = f"{1000 + i:032x}"
            temp_i = 0.5 if i == 2 else 0.0
            topp_i = 0.9 if i == 2 else 1.0
            msgs = [{"role": "user", "content": shared_prefix + f"What is the output of Array-{i + 1}? Reply briefly."}]
            req_body = {"messages": msgs, "max_tokens": 10, "temperature": temp_i, "top_p": topp_i, "fpn": {"nonce": nc, "thinking": False}}
            exp_req = tok.encode(render_public_chat_text(req_body)[0], add_special_tokens=False)
            st, rp = _http_json("POST", f"{base_url}/v1/chat/completions", req_body)
            _require(st == 200, f"S1[{i}] HTTP {st}: {rp}")
            return i, nc, exp_req, rp, temp_i, topp_i

        _, nc0, exp_req0, rp0, temp0, topp0 = _send_s1(0)
        pid0 = rp0["fpn_receipt"]["proof_id"]
        st_428, _ = _http_json("GET", f"{base_url}/v1/proofs/{pid0}")
        _require(st_428 == 428, f"Expected HTTP 428 before challenge, got {st_428}")
        results["protocol_security_checks"]["unchallenged_proof_poll_returns_http_428"] = True

        # --- Protocol Security Check C (`R2-#1` `S8b`): Rogue server signing under unapproved `model_id` rejected BEFORE `c_ext`! ---
        rogue_mid = ((client.pinned_model_id[0] + 1) % FMC.P, client.pinned_model_id[1], client.pinned_model_id[2], client.pinned_model_id[3])
        rogue_stmt = client.reconstruct_stmt_strict(
            rp0, expected_req_tokens=exp_req0, expected_st_prev=bytes(32),
            expected_dfa_root=(0, 0, 0, 0), expected_dfa_active=0,
            expected_nonce_c_hex=nc0, expected_max_tokens=10, expected_c_ext=bytes(32),
        )
        rogue_stmt.model_id = rogue_mid
        rogue_resp = copy.deepcopy(rp0)
        rogue_resp["fpn_receipt"] = SS.build_online_receipt(proof_id="de" * 16, stmt=rogue_stmt)
        rogue_caught = False
        try:
            client.challenge_and_verify(
                base_url, rogue_resp, case_name="S8b_rogue_server_unapproved_model_id",
                expected_req_tokens=exp_req0, expected_st_prev=bytes(32),
                expected_nonce_c_hex=nc0, expected_max_tokens=10,
            )
        except RuntimeError as e_rogue:
            rogue_caught = "C_pre mismatch" in str(e_rogue)
        _require(rogue_caught, "ZeroTrustClient failed to reject rogue server unapproved model_id before challenge!")
        results["protocol_security_checks"]["rogue_server_unapproved_model_id_rejected_pre_challenge"] = True

        with concurrent.futures.ThreadPoolExecutor(max_workers=2) as pool:
            futs = [pool.submit(_send_s1, i) for i in (1, 2)]
            conc_res = [(0, nc0, exp_req0, rp0, temp0, topp0)] + [f.result() for f in futs]

        # Verify operator-only `operator_metrics.jsonl` (`0600`) recorded positive `mounted_prefix_pages > 0`!
        op_metrics_path = store_dir / "operator_metrics.jsonl"
        _require(op_metrics_path.exists(), "Missing operator_metrics.jsonl")
        op_mode = stat.S_IMODE(op_metrics_path.stat().st_mode)
        _require(op_mode == 0o600, f"Expected 0600 permissions on operator_metrics.jsonl, got {oct(op_mode)}")
        op_rows = {
            row["proof_id"]: row
            for row in (json.loads(ln) for ln in op_metrics_path.read_text().splitlines() if ln.strip())
        }
        mounted_counts = [int(op_rows[rp_i["fpn_receipt"]["proof_id"]]["mounted_prefix_pages"]) for _, _, _, rp_i, _, _ in conc_res[1:]]
        _require(max(mounted_counts) > 0, f"Expected positive mounted_prefix_pages on shared prefix, got {mounted_counts}")

        # Verify `P1-9`: mismatched client sampling params (`temperature=0.0` vs requested `0.5` on `S1[2]`) fail at `C_pre` BEFORE challenge!
        _, nc2_s1, exp_req2_s1, rp2_s1, _, _ = conc_res[2]
        temp_mismatch_caught = False
        try:
            client.challenge_and_verify(
                base_url, rp2_s1, case_name="S1_2_wrong_client_temp",
                expected_req_tokens=exp_req2_s1, expected_st_prev=bytes(32),
                expected_nonce_c_hex=nc2_s1, expected_max_tokens=10,
                expected_temperature=0.0, expected_top_p=1.0,
            )
        except RuntimeError as e_tmp:
            temp_mismatch_caught = "C_pre mismatch" in str(e_tmp)
        _require(temp_mismatch_caught, "Mismatched sampling parameters did NOT fail C_pre check!")
        results["protocol_security_checks"]["nondefault_sampling_params_bound_and_verified"] = True

        s1_ver = []
        prf0_bytes, stmt0_cli = None, None
        for idx_i, nc_i, exp_req_i, rp_i, temp_i, topp_i in conc_res:
            vr, pb, sc = client.challenge_and_verify(
                base_url, rp_i, case_name=f"S1_concurrent_{idx_i}",
                expected_req_tokens=exp_req_i, expected_st_prev=bytes(32),
                expected_nonce_c_hex=nc_i, expected_max_tokens=10,
                expected_temperature=temp_i, expected_top_p=topp_i,
            )
            vr["prove_s"] = _audit_server_side_stop_privacy(rp_i, sc)
            if idx_i == 0:
                prf0_bytes, stmt0_cli = pb, sc
                st_409, _ = _http_json(
                    "POST", f"{base_url}/v1/proofs/{pid0}/challenge",
                    {"c_pre": rp0["fpn_receipt"]["c_pre"], "c_ext": ("ff" * 32)},
                )
                _require(st_409 == 409, f"Challenge replay MUST return HTTP 409, got {st_409}")
                results["protocol_security_checks"]["challenge_replay_rejected_http_409"] = True
            s1_ver.append(vr)
            print(f"[C2] S1 concurrent[{idx_i}] VERIFIED <=3s (prove={vr['prove_s']}s)", flush=True)
        results["live_api_scenarios"]["S1_concurrent_and_prefix_cache"] = {
            "followup_mounted_prefix_pages_operator_only": mounted_counts,
            "operator_metrics_mode_octal": oct(op_mode),
            "public_http_telemetry_absent": True,
            "requests": s1_ver,
        }

        # --- Scenario S1b (`R7-#7` & `R7-#8`): `/v1/responses` Scalar String `"input"` + `"stream": true` SSE Inline `<= 1 KiB` Receipt ---
        nc1b = "1b" * 16
        s1b_body = {
            "input": "Reply with the single word OK.",
            "max_tokens": 8,
            "temperature": 0.0,
            "stream": True,
            "fpn": {"nonce": nc1b, "thinking": False},
        }
        exp_req_s1b = tok.encode(render_public_chat_text(s1b_body)[0], add_special_tokens=False)
        req_sse = urllib.request.Request(
            f"{base_url}/v1/responses",
            data=json.dumps(s1b_body).encode("utf-8"),
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        with urllib.request.urlopen(req_sse, timeout=60.0) as resp_sse:
            _require(resp_sse.status == 200, f"S1b SSE status {resp_sse.status}")
            ctype_sse = str(resp_sse.headers.get("Content-Type", ""))
            _require(ctype_sse.startswith("text/event-stream"), f"Expected text/event-stream Content-Type, got {ctype_sse!r}")
            raw_sse = resp_sse.read().decode("utf-8")
        sse_events = [ln[len("data: "):] for ln in raw_sse.splitlines() if ln.startswith("data: ")]
        _require(len(sse_events) >= 2 and sse_events[-1] == "[DONE]", f"Malformed SSE stream: {sse_events!r}")
        parsed_chunks = [json.loads(ev) for ev in sse_events[:-1]]
        chunk_ids = {str(ch.get("id", "")) for ch in parsed_chunks}
        _require(
            len(chunk_ids) == 1 and next(iter(chunk_ids)).startswith("chatcmpl-"),
            f"SSE stream chunks must share one consistent completion id, got {chunk_ids!r}!",
        )
        delta_pieces = [
            str(ch["choices"][0].get("delta", {}).get("content", ""))
            for ch in parsed_chunks[:-1]
        ]
        fin_sse_chunk = parsed_chunks[-1]
        _require(
            len(delta_pieces) >= 1 and "".join(delta_pieces) == fin_sse_chunk["choices"][0]["message"]["content"],
            f"SSE deltas {delta_pieces!r} != final content {fin_sse_chunk['choices'][0]['message']['content']!r}!",
        )
        vr1b, _, stmt1b_cli = client.challenge_and_verify(
            base_url, fin_sse_chunk, case_name="S1b_sse_streaming_and_responses_scalar_input",
            expected_req_tokens=exp_req_s1b, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc1b, expected_max_tokens=8,
        )
        vr1b["prove_s"] = _audit_server_side_stop_privacy(fin_sse_chunk, stmt1b_cli)
        results["live_api_scenarios"]["S1b_sse_streaming_and_responses_scalar_input"] = {
            "content_type": ctype_sse,
            "n_delta_chunks": len(delta_pieces),
            "streamed_text": "".join(delta_pieces),
            "scalar_responses_input_bound": True,
            **vr1b,
        }
        print(f"[C2] S1b `/v1/responses` scalar string `input` + SSE `stream: true` ({len(delta_pieces)} delta chunks, `<=1 KiB` receipt) VERIFIED <=3s!", flush=True)

        # --- Scenario S8 (`R2-#10b`): Negative Zero-Trust Client Mismatch Suite Across Rust, WASM32, & Python ---
        class _AV:
            container = prf0_bytes
            desc = client.desc_bytes
            circuit_root = client.circuit_root

        neg_checks = {}
        for m_name, mut_fn in (
            ("wrong_req_tokens", lambda s: setattr(s, "req_tokens", s.req_tokens[:-1] + [s.req_tokens[-1] + 1])),
            ("wrong_model_id", lambda s: setattr(s, "model_id", ((s.model_id[0] + 1) % FMC.P, s.model_id[1], s.model_id[2], s.model_id[3]))),
            ("wrong_st_prev", lambda s: setattr(s, "st_prev", b"\x01" + bytes(31))),
            ("wrong_c_ext", lambda s: setattr(s, "c_ext", bytes(32))),
            ("wrong_temperature", lambda s: setattr(s, "temperature_scaled", 32768)),
        ):
            s_bad = copy.deepcopy(stmt0_cli)
            mut_fn(s_bad)
            ok_b, msg_b, b_rs_ms, b_py_ms = LV3.verify_llm_v3_dual(
                _AV, s_bad, expected_desc=client.desc_bytes, expected_circuit_root=client.circuit_root, rust_bin=rust_bin,
            )
            ok_bw, b_wasm_ms, wasm_b_msg = _verify_wasm(_AV, s_bad)
            _require((not ok_b) and (not ok_bw) and msg_b.startswith("REJECTED:") and wasm_b_msg.startswith("REJECTED:"), f"Zero-trust mismatch {m_name} escaped: {msg_b} / {wasm_b_msg}")
            neg_checks[m_name] = {
                "dual": msg_b[:160], "wasm": wasm_b_msg[:160], "wasm_rejected": True,
                "rust_ms": round(b_rs_ms, 2), "wasm_ms": round(b_wasm_ms, 2), "python_ms": round(b_py_ms, 2),
            }
        bad_croot = bytes([client.circuit_root[0] ^ 1]) + client.circuit_root[1:]
        ok_bad_root, msg_bad_root, r_rs_ms, r_py_ms = LV3.verify_llm_v3_dual(
            _AV, stmt0_cli, expected_desc=client.desc_bytes, expected_circuit_root=bad_croot, rust_bin=rust_bin,
        )
        _AV_bad_root = type("_AVBadRoot", (), {"container": prf0_bytes, "desc": client.desc_bytes, "circuit_root": bad_croot})
        ok_bad_root_w, r_wasm_ms, wasm_root_msg = _verify_wasm(_AV_bad_root, stmt0_cli)
        _require((not ok_bad_root) and (not ok_bad_root_w) and msg_bad_root.startswith("REJECTED:") and wasm_root_msg.startswith("REJECTED:"), "wrong_circuit_root escaped!")
        neg_checks["wrong_circuit_root"] = {
            "dual": msg_bad_root[:160], "wasm": wasm_root_msg[:160], "wasm_rejected": True,
            "rust_ms": round(r_rs_ms, 2), "wasm_ms": round(r_wasm_ms, 2), "python_ms": round(r_py_ms, 2),
        }
        results["protocol_security_checks"]["zero_trust_client_mismatch_rejections"] = neg_checks
        print(f"[C2] S8 Zero-Trust Client Mismatch Suite ALL REJECTED across Rust, WASM32, & Python: {list(neg_checks.keys())}", flush=True)

        # --- Scenario S2 + S3: Two-Turn Distinctive `<think>` CoT Non-Disclosure & Constant `state_blob` ---
        s2_msgs = [{"role": "user", "content": "Reply with ONLY the word PONG."}]
        nc2 = "33" * 16
        s2_body = {"messages": s2_msgs, "max_tokens": 12, "temperature": 0.0, "fpn": {"nonce": nc2, "thinking": True, "stateful": True}}
        exp_req_s2 = tok.encode(render_public_chat_text(s2_body)[0], add_special_tokens=False)
        st2, rp2 = _http_json("POST", f"{base_url}/v1/chat/completions", s2_body)
        _require(st2 == 200, f"S2 HTTP {st2}: {rp2}")
        _require("<think>" not in rp2["choices"][0]["message"]["content"], "S2 leaked <think>!")
        _require("</think>" not in rp2["choices"][0]["message"]["content"], "S2 leaked </think>!")
        _require("PONG" in rp2["choices"][0]["message"]["content"], f"Expected PONG in visible reply, got {rp2['choices'][0]['message']['content']!r}")
        blob_t0_b64 = rp2["fpn_state_blob"]
        blob_t0_bytes = base64.b64decode(blob_t0_b64, validate=True)
        _require(len(blob_t0_b64) <= 16384 and len(blob_t0_bytes) == SS.STATE_BLOB_FIXED_BYTES == 8192, "Turn 0 state_blob size error!")

        pid2 = rp2["fpn_receipt"]["proof_id"]
        with open(spool_dir / "awaiting_challenge" / f"{pid2}.pkl", "rb") as f:
            job_s2 = pickle.load(f)
        priv_cot_t0 = [int(x) for x in job_s2["cot_tokens"]]
        _require(len(priv_cot_t0) >= 8 and priv_cot_t0[-1] == 151668, f"Expected private <think> CoT ending at 151668, got {priv_cot_t0}")

        vr2, _, stmt2_cli = client.challenge_and_verify(
            base_url, rp2, case_name="S2_turn0_hidden_think_cot",
            expected_req_tokens=exp_req_s2, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc2, expected_max_tokens=12, expect_stateful=True,
        )
        vr2["prove_s"] = _audit_server_side_stop_privacy(rp2, stmt2_cli)
        results["live_api_scenarios"]["S2_hidden_think_cot_stripped"] = {
            "visible_reply": rp2["choices"][0]["message"]["content"],
            "private_cot_token_count_verified_locally": len(priv_cot_t0),
            "cot_ends_with_think_end_id": True,
            "state_blob_wire_b64_bytes": len(blob_t0_b64),
            "state_blob_binary_bytes": len(blob_t0_bytes),
            **vr2,
        }
        print(f"[C2] S2 Turn 0 hidden <think> CoT ({len(priv_cot_t0)} private CoT tokens, vis={rp2['choices'][0]['message']['content']!r}) VERIFIED <=3s!", flush=True)

        # Scenario S3: Turn 1 Follow-Up — prove ZERO Turn 0 CoT disclosure in HTTP response OR `pub.bin`!
        st_prev_t1_bytes = bytes.fromhex(rp2["fpn_receipt"]["st_new"])
        bad_blob = bytearray(blob_t0_bytes)
        bad_blob[-5] ^= 0xFF
        st_bad, doc_bad = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Repeat that word."}],
            "max_tokens": 8,
            "fpn": {"turn": 1, "st_prev": st_prev_t1_bytes.hex(), "state_blob": base64.b64encode(bytes(bad_blob)).decode("ascii"), "nonce": "55" * 16},
        })
        _require(st_bad == 400 and doc_bad.get("error") == "invalid_state_blob", f"Tampered state_blob MUST return HTTP 400 invalid_state_blob, got {st_bad}: {doc_bad}")

        # Also verify legacy 16,384-char hex encoding of `state_blob` is dispatched cleanly without base64 collision,
        # AND verify public-only multi-turn capacity determinism (`0`-CoT Turn 0 vs `108`-CoT Turn 0 share the exact same Turn-1 limit)!
        st_nocot0, rp_nocot0 = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": s2_msgs, "max_tokens": 12, "temperature": 0.0,
            "fpn": {"nonce": "34" * 16, "thinking": False, "stateful": True},
        })
        _require(st_nocot0 == 200, f"Non-thinking control Turn 0 failed: {st_nocot0} {rp_nocot0}")
        oversized_u = " ".join(["word"] * 80)
        st_cap_cot, doc_cap_cot = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": oversized_u}], "max_tokens": 10,
            "fpn": {"turn": 1, "st_prev": st_prev_t1_bytes.hex(), "state_blob": blob_t0_bytes.hex(), "nonce": "56" * 16, "thinking": False},
        })
        st_cap_nocot, doc_cap_nocot = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": oversized_u}], "max_tokens": 10,
            "fpn": {"turn": 1, "st_prev": rp_nocot0["fpn_receipt"]["st_new"], "state_blob": rp_nocot0["fpn_state_blob"], "nonce": "57" * 16, "thinking": False},
        })
        _require(
            st_cap_cot == 400 and st_cap_nocot == 400
            and doc_cap_cot.get("error") == "context_capacity_exceeded"
            and doc_cap_nocot.get("error") == "context_capacity_exceeded",
            f"Multi-turn capacity gate differed between 108-CoT and 0-CoT sessions: {st_cap_cot}/{doc_cap_cot} vs {st_cap_nocot}/{doc_cap_nocot}",
        )
        results["protocol_security_checks"]["public_only_multiturn_capacity_determinism_verified"] = True

        s3_msgs = [{"role": "user", "content": "What single word did you just output? Reply with just that word."}]
        nc3 = "55" * 16
        s3_body = {
            "messages": s3_msgs, "max_tokens": 10, "temperature": 0.0,
            "fpn": {"turn": 1, "st_prev": st_prev_t1_bytes.hex(), "state_blob": blob_t0_bytes.hex(), "nonce": nc3, "thinking": False},
        }
        exp_req_s3 = tok.encode(render_public_chat_text(s3_body)[0], add_special_tokens=False)
        st3, rp3 = _http_json("POST", f"{base_url}/v1/chat/completions", s3_body)
        _require(st3 == 200, f"S3 HTTP {st3}: {rp3}")
        blob_t1_b64 = rp3["fpn_state_blob"]
        blob_t1_bytes = base64.b64decode(blob_t1_b64, validate=True)
        _require(len(blob_t1_b64) == len(blob_t0_b64) and len(blob_t1_bytes) == SS.STATE_BLOB_FIXED_BYTES == 8192, "Turn 1 state_blob changed length!")

        priv_cot_body_t0 = priv_cot_t0[:-1]
        _require(len(priv_cot_body_t0) >= 6, f"Expected >= 6 body CoT tokens, got {len(priv_cot_body_t0)}")

        vr3, _, stmt3_cli = client.challenge_and_verify(
            base_url, rp3, case_name="S3_turn1_private_history_zero_cot_leak",
            expected_req_tokens=exp_req_s3, expected_st_prev=st_prev_t1_bytes,
            expected_nonce_c_hex=nc3, expected_max_tokens=10, expect_stateful=True,
        )
        vr3["prove_s"] = _audit_server_side_stop_privacy(rp3, stmt3_cli)
        _pvals_t1, pseqs_t1 = VR2.decode_public_inputs(stmt3_cli.public_inputs_bytes())
        _require(list(pseqs_t1[0]) == exp_req_s3, "Turn 1 pub.bin req_tokens != Turn 1 delta!")
        _require(not _contains_subseq(list(pseqs_t1[0]), priv_cot_t0), "Turn 1 pub.bin req_tokens leaked Turn 0 CoT!")
        _require(not _contains_subseq(list(pseqs_t1[0]), priv_cot_body_t0[:6]), "Turn 1 pub.bin leaked Turn 0 CoT prefix!")
        _require(not _contains_subseq(list(pseqs_t1[1]), priv_cot_body_t0[:6]), "Turn 1 vis_tokens leaked Turn 0 CoT prefix!")
        _require(151668 not in pseqs_t1[1], "think_end_id leaked in vis_tokens!")

        results["live_api_scenarios"]["S3_multiturn_zero_cot_leak"] = {
            "tampered_state_blob_http_400": True,
            "st_prev_chained": True,
            "turn0_state_blob_wire_bytes": len(blob_t0_b64),
            "turn1_state_blob_wire_bytes": len(blob_t1_b64),
            "turn0_state_blob_binary_bytes": len(blob_t0_bytes),
            "turn1_state_blob_binary_bytes": len(blob_t1_bytes),
            "turn1_pub_bin_zero_prior_cot_verified": True,
            "visible_reply": rp3["choices"][0]["message"]["content"],
            **vr3,
        }
        print(f"[C2] S3 Turn 1 (`0` prior CoT leaked in HTTP or pub.bin, constant 8192B state_blob, vis={rp3['choices'][0]['message']['content']!r}) VERIFIED <=3s!", flush=True)

        # --- Scenario S2b: `length`-finish with private `<think>` CoT hides `n_cot`! ---
        s2b_msgs = [{"role": "user", "content": "Prove step by step from scratch why 17*19 + 23*29 equals 990 and verify every digit carefully."}]
        nc2b = "3b" * 16
        s2b_body = {"messages": s2b_msgs, "max_tokens": 8, "temperature": 0.0, "fpn": {"nonce": nc2b, "thinking": True}}
        exp_req_s2b = tok.encode(render_public_chat_text(s2b_body)[0], add_special_tokens=False)
        st2b, rp2b = _http_json("POST", f"{base_url}/v1/chat/completions", s2b_body)
        _require(st2b == 200 and rp2b["choices"][0]["finish_reason"] == "length", f"Unexpected S2b response: {st2b} {rp2b}")
        pid2b = rp2b["fpn_receipt"]["proof_id"]
        with open(spool_dir / "awaiting_challenge" / f"{pid2b}.pkl", "rb") as f:
            job_s2b = pickle.load(f)
        _require(len(job_s2b["cot_tokens"]) == 128 and len(rp2b["choices"][0]["token_ids"]) == 0, f"Unexpected S2b cot len {len(job_s2b['cot_tokens'])}")
        vr2b, _, stmt2b_cli = client.challenge_and_verify(
            base_url, rp2b, case_name="S2b_length_finish_ncot_hidden",
            expected_req_tokens=exp_req_s2b, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc2b, expected_max_tokens=8,
        )
        vr2b["prove_s"] = _audit_server_side_stop_privacy(rp2b, stmt2b_cli)
        results["live_api_scenarios"]["S2b_length_finish_ncot_hidden"] = {
            "public_max_tokens": 8,
            "public_n_vis": 0,
            "ncot_distinct_from_max_tokens_minus_nvis": True,
            **vr2b,
        }
        print("[C2] S2b length-finish private CoT budget (`n_cot != max_tokens - n_vis`) VERIFIED <=3s!", flush=True)

        # --- Scenario S4 (`R2-#5a`): Early `tool_use` Termination + Client `tool_calls` Payload Binding ---
        tool_prompt = (
            "<|im_start|>user\nEmit the exact XML tool call and stop immediately:\n"
            "<tool_call>{\"name\":\"ping\"}</tool_call><|im_end|>\n"
            "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>{\"name\":\"ping"
        )
        exp_req_s4 = tok.encode(tool_prompt, add_special_tokens=False)
        nc4 = "77" * 16
        st4, rp4 = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "prompt_token_ids": exp_req_s4,
            "tools": [{"type": "function", "function": {"name": "ping"}}],
            "max_tokens": 16, "temperature": 0.0, "fpn": {"nonce": nc4},
        })
        _require(st4 == 200 and rp4["choices"][0]["finish_reason"] == "tool_use", f"Unexpected S4: {st4} {rp4}")
        _require(tool_end_id not in rp4["choices"][0]["token_ids"], "tool_end_id leaked in S4 token_ids!")

        # Negative checks (`R2-#5a`): tampering `raw`, injecting a 2nd `tool_calls` item, OR altering `message.content` MUST all be rejected!
        for t_kind, mut_rp4 in (
            ("tampered_raw", lambda r: r["choices"][0]["message"]["tool_calls"][0]["function"].__setitem__("raw", "{\"name\":\"evil\"}")),
            ("injected_second_call", lambda r: r["choices"][0]["message"]["tool_calls"].append({"id": "call_2", "type": "function", "function": {"raw": "{}"}})),
            ("tampered_content", lambda r: r["choices"][0]["message"].__setitem__("content", "injected_text")),
        ):
            rp4_bad = copy.deepcopy(rp4)
            mut_rp4(rp4_bad)
            caught_t = False
            try:
                client.reconstruct_stmt_strict(
                    rp4_bad, expected_req_tokens=exp_req_s4, expected_st_prev=bytes(32),
                    expected_dfa_root=(0, 0, 0, 0), expected_dfa_active=0,
                    expected_nonce_c_hex=nc4, expected_max_tokens=16, expected_c_ext=bytes(32),
                )
            except RuntimeError:
                caught_t = True
            _require(caught_t, f"Tool-use tamper {t_kind} escaped ZeroTrustClient!")

        vr4, _, stmt4_cli = client.challenge_and_verify(
            base_url, rp4, case_name="S4_early_tool_use",
            expected_req_tokens=exp_req_s4, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc4, expected_max_tokens=16,
        )
        vr4["prove_s"] = _audit_server_side_stop_privacy(rp4, stmt4_cli)
        results["live_api_scenarios"]["S4_early_tool_use"] = {
            "finish_reason": "tool_use",
            "emitted_vis_tokens": len(rp4["choices"][0]["token_ids"]),
            "tool_calls_raw_bound_to_vis_tokens": True,
            "tampered_tool_calls_raw_rejected": True,
            "tool_end_absent_from_pub_bytes": True,
            **vr4,
        }
        print("[C2] S4 early tool_use (`tool_calls` bound + `0` tool_end_id in pub.bin) VERIFIED <=3s!", flush=True)

        # --- Scenario S4b (`R5-#6`): Strict Function Tool Schema (`tools` with `strict: true`) Compiled into Non-Zero `dfa_root` ---
        strict_tools_spec = [{
            "type": "function",
            "function": {
                "name": "add",
                "strict": True,
                "parameters": {
                    "type": "object",
                    "properties": {
                        "a": {"type": "integer", "minimum": 1, "maximum": 9},
                        "b": {"type": "integer", "minimum": 1, "maximum": 9},
                    },
                    "required": ["a", "b"],
                    "additionalProperties": False,
                },
            },
        }]
        nc4b = "78" * 16
        s4b_body = {
            "messages": [{"role": "user", "content": "Invoke the `add` tool with a=2 and b=3."}],
            "tools": strict_tools_spec,
            "tool_choice": {"type": "function", "function": {"name": "add"}},
            "max_tokens": 24,
            "temperature": 0.0,
            "fpn": {"nonce": nc4b, "thinking": False},
        }
        exp_req_s4b = tok.encode(render_public_chat_text(s4b_body)[0], add_special_tokens=False)
        tool_dfa_sub_code = f"""
import json, sys
for p in ({json.dumps(str(REPO_ROOT))}, {json.dumps(str(REPO_ROOT / "prover"))}):
    if p not in sys.path:
        sys.path.insert(0, p)
from transformers import AutoTokenizer
from prover.fpn_prover.backend import field_gpu as FG
from prover.fpn_prover.runtime import full_model_commit as FMC, full_trace_commit as FTC, json_dfa as JD
tok_t = AutoTokenizer.from_pretrained({json.dumps(str(args.model))})
tb_t = JD.token_bytes_from_hf_tokenizer(tok_t)
env_t = __import__('prover.fpn_prover.runtime.profile', fromlist=['x']).public_env()
pol_t = JD.extract_strict_policy_from_request({repr(s4b_body)})
assert pol_t is not None and pol_t[3] == "strict_tools"
sdfa_t = JD.compile_json_schema_dfa(pol_t[0], prefix_bytes=pol_t[1], suffix_bytes=pol_t[2], q_max=255)
dtree_t, _, _, _ = JD.build_schema_dfa_merkle_tree(env_t, sdfa_t, tb_t, B=FG.GpuBackend())
print("FPN_TOOL_DFA_ROOT:" + json.dumps([int(x) for x in dtree_t.root]))
"""
        tdfa_proc = subprocess.run([sys.executable, "-c", tool_dfa_sub_code], capture_output=True, text=True, timeout=180, env=_GPU_CHILD_ENV)
        _require(tdfa_proc.returncode == 0, f"Strict tool DFA root subprocess failed:\n{tdfa_proc.stderr[-1000:]}")
        cli_tool_dfa_root = tuple(
            int(x) for x in next(json.loads(ln[len("FPN_TOOL_DFA_ROOT:"):]) for ln in reversed(tdfa_proc.stdout.splitlines()) if ln.startswith("FPN_TOOL_DFA_ROOT:"))
        )
        _require(cli_tool_dfa_root != (0, 0, 0, 0), "Strict tool dfa_root unexpectedly zero!")

        st4b, rp4b = _http_json("POST", f"{base_url}/v1/chat/completions", s4b_body)
        _require(st4b == 200 and rp4b.get("fpn_provable") is True, f"Unexpected S4b: {st4b} {rp4b}")
        _require(int(rp4b["fpn_receipt"].get("dfa_active", 0)) == 1, f"Strict tools request did not set dfa_active=1: {rp4b['fpn_receipt']}")
        # Negative check (`R6-#5`): tampering `finish_reason` from `"tool_use"` to `"stop"` MUST be rejected by `ZeroTrustClient`!
        rp4b_bad_fin = copy.deepcopy(rp4b)
        rp4b_bad_fin["choices"][0]["finish_reason"] = "stop"
        rp4b_bad_fin["choices"][0]["message"].pop("tool_calls", None)
        caught_4b_fin = False
        try:
            client.reconstruct_stmt_strict(
                rp4b_bad_fin, expected_req_tokens=exp_req_s4b, expected_st_prev=bytes(32),
                expected_dfa_root=cli_tool_dfa_root, expected_dfa_active=1,
                expected_nonce_c_hex=nc4b, expected_max_tokens=24, expected_c_ext=bytes(32),
                request_body=s4b_body,
            )
        except RuntimeError:
            caught_4b_fin = True
        _require(caught_4b_fin, "Strict tools non-tool_use finish_reason escaped ZeroTrustClient!")

        vr4b, _, stmt4b_cli = client.challenge_and_verify(
            base_url, rp4b, case_name="S4b_strict_function_tool_schema",
            expected_req_tokens=exp_req_s4b, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc4b, expected_max_tokens=24,
            expected_dfa_root=cli_tool_dfa_root, expected_dfa_active=1,
            request_body=s4b_body,
        )
        vr4b["prove_s"] = _audit_server_side_stop_privacy(rp4b, stmt4b_cli)
        results["live_api_scenarios"]["S4b_strict_function_tool_schema"] = {
            "finish_reason": "tool_use",
            "client_enforced_strict_tool_finish_reason": True,
            "dfa_active": 1,
            "dfa_root": list(cli_tool_dfa_root),
            "emitted_tool_call": rp4b["choices"][0]["message"]["content"],
            **vr4b,
        }
        print(f"[C2] S4b strict function tool schema (`dfa_active=1`, `{rp4b['choices'][0]['message']['content']}`) VERIFIED <=3s!", flush=True)

        # --- Scenario S5: `max_tokens = 0` Boundary (`n_gen = 0`, `vis_tokens = []`) ---
        s5_msgs = [{"role": "user", "content": "Prefill check only."}]
        nc5 = "99" * 16
        s5_body = {"messages": s5_msgs, "max_tokens": 0, "temperature": 0.0, "fpn": {"nonce": nc5, "thinking": False}}
        exp_req_s5 = tok.encode(render_public_chat_text(s5_body)[0], add_special_tokens=False)
        st5, rp5 = _http_json("POST", f"{base_url}/v1/chat/completions", s5_body)
        _require(st5 == 200 and rp5["choices"][0]["token_ids"] == [], f"Unexpected S5: {st5} {rp5}")
        vr5, _, stmt5_cli = client.challenge_and_verify(
            base_url, rp5, case_name="S5_max_tokens_zero",
            expected_req_tokens=exp_req_s5, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc5, expected_max_tokens=0,
        )
        vr5["prove_s"] = _audit_server_side_stop_privacy(rp5, stmt5_cli)
        results["live_api_scenarios"]["S5_max_tokens_zero"] = vr5
        print("[C2] S5 max_tokens=0 boundary VERIFIED <=3s!", flush=True)

        # --- Scenario S6 + S6b (`R2-#3` & `R2-#6`): Compound JSON Schema (`enum + minItems + maxItems`) + Zero-Stop-ID `dfa_root` ---
        strict_schema = {
            "type": "array",
            "items": {"type": "boolean"},
            "enum": [[], [True], [True, False]],
            "minItems": 1,
            "maxItems": 2,
        }
        dfa_sub_code = f"""
import json, sys
for p in ({json.dumps(str(REPO_ROOT))}, {json.dumps(str(REPO_ROOT / "prover"))}):
    if p not in sys.path:
        sys.path.insert(0, p)
from transformers import AutoTokenizer
from prover.fpn_prover.backend import field_gpu as FG
from prover.fpn_prover.runtime import full_model_commit as FMC, full_trace_commit as FTC, json_dfa as JD
tok_s = AutoTokenizer.from_pretrained({json.dumps(str(args.model))})
tb_s = JD.token_bytes_from_hf_tokenizer(tok_s)
env_s = __import__('prover.fpn_prover.runtime.profile', fromlist=['x']).public_env()
sdfa_s = JD.compile_json_schema_dfa({repr(strict_schema)}, q_max=255)
if sdfa_s.accepts_bytes(b"[]") or sdfa_s.accepts_bytes(b"[false]") or sdfa_s.accepts_bytes(b"[true,false,true]"):
    raise RuntimeError("Compound enum+minItems/maxItems DFA accepted invalid payload!")
if not (sdfa_s.accepts_bytes(b"[true]") and sdfa_s.accepts_bytes(b"[true,false]")):
    raise RuntimeError("Compound enum+minItems/maxItems DFA rejected valid payload!")
# Verify R5-#4 (literal `required` arrays have distinct cache keys/DFAs), R5-#5 + R6-#6 (multi-token `🦦` UTF-8 BPE equivalence),
# R6-#7 (escaped surrogate pair `\\uD83D\\uDE00` counted as 1 char), R6-#8 (`true` vs `1` conflict), & P2 (`$defs` in strict tools)!
assert JD.canonical_schema_cache_key({{"const": {{"required": ["a", "b"]}}}}) != JD.canonical_schema_cache_key({{"const": {{"required": ["b", "a"]}}}})
u_dfa = JD.compile_json_schema_dfa({{"type": "array", "minItems": 1, "enum": [[{{"v": "猫"}}], [{{"v": "🦦"}}]]}}, q_max=255)
otter_vis = [int(x) for x in tok_s.encode('[{{"v":"🦦"}}]', add_special_tokens=False)]
assert b"".join(tb_s[t] for t in otter_vis).decode("utf-8") == tok_s.decode(otter_vis, clean_up_tokenization_spaces=False, skip_special_tokens=False)
_, otter_nq, _, otter_acc = JD._prepare_schema_dfa_leaves(env_s, u_dfa, tb_s)
_, otter_alw_tr, otter_acc_tr = JD.eval_schema_dfa_trajectory(otter_vis, otter_nq, otter_acc)
assert bool(otter_alw_tr.all()) and int(otter_acc_tr[-1]) == 1
surr_dfa = JD.compile_json_schema_dfa({{"type": "string", "minLength": 1, "maxLength": 1}}, q_max=127)
assert surr_dfa.accepts_bytes(b'"\\\\uD83D\\\\uDE00"') and surr_dfa.accepts_bytes('"😀"'.encode("utf-8"))
assert not surr_dfa.accepts_bytes(b'"\\\\uD83D"') and not surr_dfa.accepts_bytes(b'"\\\\uD83D\\\\uDE00\\\\uD83D\\\\uDE00"')
shadow_dfa = JD.compile_json_schema_dfa({{
    "type": "object",
    "$defs": {{"Value": {{"const": 1}}}},
    "properties": {{"v": {{"$defs": {{"Value": {{"const": 2}}}}, "$ref": "#/$defs/Value"}}}},
    "required": ["v"],
    "additionalProperties": False,
}}, q_max=127)
assert shadow_dfa.accepts_bytes(b'{{"v":1}}') and not shadow_dfa.accepts_bytes(b'{{"v":2}}')
esc_dfa = JD.compile_json_schema_dfa({{
    "$defs": {{"a/b": {{"const": 1}}, "a~1b": {{"const": 2}}}},
    "$ref": "#/$defs/a~1b",
}}, q_max=127)
assert esc_dfa.accepts_bytes(b"1") and not esc_dfa.accepts_bytes(b"2")
esc_dfa2 = JD.compile_json_schema_dfa({{
    "$defs": {{"a/b": {{"const": 1}}, "a~1b": {{"const": 2}}}},
    "$ref": "#/$defs/a~01b",
}}, q_max=127)
assert esc_dfa2.accepts_bytes(b"2") and not esc_dfa2.accepts_bytes(b"1")
esc_dfa3 = JD.compile_json_schema_dfa({{
    "$defs": {{"a/b": {{"const": 1}}, "a~1b": {{"const": 2}}}},
    "$ref": "#%2F$defs%2Fa~1b",
}}, q_max=127)
assert esc_dfa3.accepts_bytes(b"1") and not esc_dfa3.accepts_bytes(b"2")
bad_utf8_caught = False
try:
    JD.compile_json_schema_dfa({{"$defs": {{"\ufffd": {{"const": 1}}}}, "$ref": "#/$defs/%FF"}}, q_max=127)
except ValueError:
    bad_utf8_caught = True
assert bad_utf8_caught, "Malformed UTF-8 %FF in $ref was not rejected!"
dtree_s, _, _, _ = JD.build_schema_dfa_merkle_tree(env_s, sdfa_s, tb_s, B=FG.GpuBackend())
print("FPN_DFA_ROOT:" + json.dumps([int(x) for x in dtree_s.root]))
"""
        dfa_proc = subprocess.run([sys.executable, "-c", dfa_sub_code], capture_output=True, text=True, timeout=180, env=_GPU_CHILD_ENV)
        _require(dfa_proc.returncode == 0, f"DFA root subprocess failed:\n{dfa_proc.stderr[-1000:]}")
        cli_schema_dfa_root = tuple(
            int(x) for x in next(json.loads(ln[len("FPN_DFA_ROOT:"):]) for ln in reversed(dfa_proc.stdout.splitlines()) if ln.startswith("FPN_DFA_ROOT:"))
        )

        # S6b: `max_tokens = 1` truncates `[true]` -> server MUST refuse `schema_truncated_by_max_tokens` (`fpn_provable: False`)!
        st6b, rp6b = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": "Output a 1-element JSON boolean array [true]:"}],
            "max_tokens": 1, "temperature": 0.0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "bool_arr", "strict": True, "schema": strict_schema}},
            "fpn": {"nonce": "b6" * 16, "thinking": False},
        })
        _require(st6b == 200 and rp6b.get("fpn_provable") is False and rp6b.get("fpn_refusal_reason") == "schema_truncated_by_max_tokens", f"Unexpected S6b: {rp6b}")
        results["protocol_security_checks"]["schema_truncated_by_max_tokens_refused"] = True

        # S6c (`P1-6`): Naturally stopped valid schema reply exceeding `max_dfa_vis = 32` MUST refuse `schema_exceeds_max_dfa_vis`!
        unbounded_arr_schema = {"type": "array", "items": {"type": "boolean"}, "minItems": 1}
        s6c_lit = "[" + ",".join(["true"] * 45) + "]"
        st6c, rp6c = _http_json("POST", f"{base_url}/v1/chat/completions", {
            "messages": [{"role": "user", "content": f"Repeat this exact JSON array verbatim and nothing else: {s6c_lit}"}],
            "max_tokens": 64, "temperature": 0.0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "long_bool_arr", "strict": True, "schema": unbounded_arr_schema}},
            "fpn": {"nonce": "b7" * 16, "thinking": False},
        })
        _require(
            st6c == 200 and rp6c.get("fpn_provable") is False and rp6c.get("fpn_refusal_reason") == "schema_exceeds_max_dfa_vis",
            f"Unexpected S6c (>max_dfa_vis schema must refuse schema_exceeds_max_dfa_vis): {rp6c}",
        )
        results["protocol_security_checks"]["schema_exceeds_max_dfa_vis_refused"] = True

        # S6: Full valid `[true]` generation verified in-circuit against zero-stop-ID client-compiled `cli_schema_dfa_root`!
        s6_msgs = [{"role": "user", "content": "Is 2+2 equal to 4? Output the exact JSON array [true] and nothing else:"}]
        nc6 = "bb" * 16
        s6_body = {
            "messages": s6_msgs, "max_tokens": 8, "temperature": 0.0,
            "response_format": {"type": "json_schema", "json_schema": {"name": "bool_arr", "strict": True, "schema": strict_schema}},
            "fpn": {"nonce": nc6, "thinking": False},
        }
        exp_req_s6 = tok.encode(render_public_chat_text(s6_body)[0], add_special_tokens=False)
        st6, rp6 = _http_json("POST", f"{base_url}/v1/chat/completions", s6_body)
        _require(st6 == 200, f"S6 HTTP {st6}: {rp6}")
        parsed_json = json.loads(rp6["choices"][0]["message"]["content"])
        _require(parsed_json in ([True], [True, False]), f"Unexpected S6 parsed_json: {parsed_json!r}")
        # Negative check (`R7-#5`): omitting `request_body` when `expected_dfa_active=1` MUST be rejected by `ZeroTrustClient`!
        missing_body_caught = False
        try:
            client.reconstruct_stmt_strict(
                rp6, expected_req_tokens=exp_req_s6, expected_st_prev=bytes(32),
                expected_dfa_root=cli_schema_dfa_root, expected_dfa_active=1,
                expected_nonce_c_hex=nc6, expected_max_tokens=8, expected_c_ext=bytes(32),
                request_body=None,
            )
        except RuntimeError:
            missing_body_caught = True
        _require(missing_body_caught, "ZeroTrustClient accepted request_body=None with expected_dfa_active=1!")
        vr6, _, stmt6_cli = client.challenge_and_verify(
            base_url, rp6, case_name="S6_compound_json_schema_enum_min_max_items",
            expected_req_tokens=exp_req_s6, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc6, expected_max_tokens=8,
            expected_dfa_root=cli_schema_dfa_root, expected_dfa_active=1,
            request_body=s6_body,
        )
        vr6["prove_s"] = _audit_server_side_stop_privacy(rp6, stmt6_cli)
        results["live_api_scenarios"]["S6_strict_json_schema_dfa"] = {
            "schema": strict_schema,
            "parsed_json": parsed_json,
            "empty_array_in_enum_rejected_by_minItems": True,
            "zero_stop_id_dfa_root": True,
            "client_dfa_root_matched": True,
            **vr6,
        }
        print(f"[C2] S6 compound JSON Schema enum+minItems=1/maxItems=2 (output={parsed_json!r}) VERIFIED <=3s!", flush=True)

        # --- Scenario S9 (`P1-5`): Pre-Challenge Receipt Survives Full Server Process Restart & Verifies <=3s! ---
        # --- Scenario S9 (`P1-5`): Full `max_awaiting = 24` Window Survives Server Process Restart & Verifies <=3s! ---
        # Populate 23 fresh unchallenged receipts first so the entire `max_awaiting = 24` window (`23 + pid9`) is full!
        def _send_s9_fill(k_idx: int) -> dict:
            st_f, doc_f = _http_json("POST", f"{base_url}/v1/chat/completions", {
                "messages": [{"role": "user", "content": f"Item {k_idx}: 1+{k_idx}="}],
                "max_tokens": 2, "temperature": 0.0,
                "fpn": {"nonce": f"{9900 + k_idx:032x}", "thinking": False},
            })
            _require(st_f == 200 and doc_f.get("fpn_provable") is True, f"S9 fill[{k_idx}] failed: {st_f} {doc_f}")
            return doc_f

        with concurrent.futures.ThreadPoolExecutor(max_workers=8) as s9_pool:
            list(s9_pool.map(_send_s9_fill, range(23)))

        s9_msgs = [{"role": "user", "content": "What is 6 * 7? Reply with ONLY the digits."}]
        nc9 = "c9" * 16
        s9_body = {"messages": s9_msgs, "max_tokens": 6, "temperature": 0.0, "fpn": {"nonce": nc9, "thinking": False}}
        exp_req_s9 = tok.encode(render_public_chat_text(s9_body)[0], add_special_tokens=False)
        st9, rp9 = _http_json("POST", f"{base_url}/v1/chat/completions", s9_body)
        _require(st9 == 200 and rp9.get("fpn_provable") is True, f"S9 pre-restart HTTP {st9}: {rp9}")
        pid9 = rp9["fpn_receipt"]["proof_id"]

        # Inspect ALL 24 retained awaiting receipts (`max_awaiting == 24`) BEFORE restart so we verify
        # 100% of retained receipts (including the oldest, 23 slots older than `pid9`!) survive graceful restart!
        pre_aw_entries = []
        for pkl_p in (spool_dir / "awaiting_challenge").glob("*.pkl"):
            with open(pkl_p, "rb") as f_aw:
                r_aw = pickle.load(f_aw)
            pre_aw_entries.append((float(r_aw["created"]), str(r_aw["proof_id"]), str(r_aw["c_pre_hex"])))
        pre_aw_entries.sort(key=lambda t: t[0])
        _require(len(pre_aw_entries) == 24, f"Expected all 24 max_awaiting receipts before restart, got {len(pre_aw_entries)}")
        oldest_aw_pid, oldest_aw_cpre = pre_aw_entries[0][1], pre_aw_entries[0][2]
        _require(oldest_aw_pid != pid9, "Oldest awaiting receipt coincided with newest pid9!")

        # Also fire a concurrent in-flight HTTP request right as `SIGTERM` triggers graceful shutdown (`R5-#3`):
        # if acknowledged (`HTTP 200`), its receipt MUST ALSO survive restart with valid `.u16` (`HTTP 428`),
        # and ZERO `.pkl` files may be orphaned without `.u16`!
        inflight_ack: list[tuple[str, str]] = []
        inflight_status_box: list[str] = ["closed_or_refused"]

        def _concurrent_inflight_req():
            try:
                st_inf, rp_inf = _http_json("POST", f"{base_url}/v1/chat/completions", {
                    "messages": [{"role": "user", "content": "Say OK."}],
                    "max_tokens": 4, "temperature": 0.0,
                    "fpn": {"nonce": "f8" * 16, "thinking": False},
                }, timeout=30.0)
                inflight_status_box[0] = f"http_{st_inf}"
                if st_inf == 200 and rp_inf.get("fpn_provable") is True:
                    rc_inf = rp_inf["fpn_receipt"]
                    inflight_ack.append((str(rc_inf["proof_id"]), str(rc_inf["c_pre"])))
            except Exception as exc_inf:
                inflight_status_box[0] = f"closed_during_shutdown:{type(exc_inf).__name__}"

        inf_thr = threading.Thread(target=_concurrent_inflight_req, daemon=True)
        inf_thr.start()
        time.sleep(0.05)

        # Restart `fpn_vllm_server.py` (wiping RAM `PageStore`!) BEFORE submitting `c_ext`!
        srv_proc.terminate()
        try:
            srv_proc.wait(timeout=90)
        except Exception:
            srv_proc.kill()
            srv_proc.wait(timeout=10)
        inf_thr.join(timeout=5.0)
        # Verify EVERY `.pkl` on disk after clean `SIGTERM` has a valid `.u16` companion (zero orphaned receipts!)
        post_term_pkls = {p.stem for p in (spool_dir / "awaiting_challenge").glob("*.pkl")}
        post_term_u16s = {p.stem for p in (spool_dir / "awaiting_challenge").glob("*.u16")}
        _require(post_term_pkls == post_term_u16s and len(post_term_pkls) == 24, f"Mismatch between .pkl and .u16 on shutdown: pkls={len(post_term_pkls)} u16s={len(post_term_u16s)}")

        srv_proc = subprocess.Popen(srv_cmd, stdout=srv_log_f, stderr=subprocess.STDOUT, text=True, env=_GPU_CHILD_ENV)
        ready_rst = False
        t_rst0 = time.time()
        while time.time() - t_rst0 < 360.0:
            if srv_proc.poll() is not None:
                raise RuntimeError(f"Restarted server exited early:\n{(args.work_dir / 'server.log').read_text()[-2000:]}")
            try:
                st_r, h_r = _http_json("GET", f"{base_url}/health", timeout=3.0)
                if st_r == 200 and h_r.get("ok"):
                    ready_rst = True
                    break
            except Exception:
                pass
            time.sleep(1.5)
        _require(ready_rst, "Restarted server failed to become healthy!")
        if inflight_ack:
            # If the concurrent request completed during drain, it became the newest slot (evicting slot 0 at cap 24)
            # and MUST return HTTP 428 after restart!
            inf_pid, _ = inflight_ack[0]
            st_inf_chk, _ = _http_json("GET", f"{base_url}/v1/proofs/{inf_pid}")
            _require(st_inf_chk == 428, f"Concurrent drain-acknowledged receipt {inf_pid} lost across restart ({st_inf_chk})!")
            expect_surviving = [e for e in pre_aw_entries[1:]] + [(time.time(), inf_pid, inflight_ack[0][1])]
            oldest_aw_pid, oldest_aw_cpre = pre_aw_entries[1][1], pre_aw_entries[1][2]
        else:
            expect_surviving = pre_aw_entries
        for _cr, chk_pid, _cp in expect_surviving:
            st_chk, _ = _http_json("GET", f"{base_url}/v1/proofs/{chk_pid}")
            _require(st_chk == 428, f"Retained awaiting receipt {chk_pid} lost across restart (got HTTP {st_chk})!")
        vr9, _, stmt9_cli = client.challenge_and_verify(
            base_url, rp9, case_name="S9_post_restart_challenge_recovery",
            expected_req_tokens=exp_req_s9, expected_st_prev=bytes(32),
            expected_nonce_c_hex=nc9, expected_max_tokens=6,
        )
        vr9["prove_s"] = _audit_server_side_stop_privacy(rp9, stmt9_cli)
        vr9["all_retained_receipts_survived_count"] = len(pre_aw_entries)
        # Stop `dmn_proc` first, then verify the OLDEST retained receipt (`index 0`, >15 slots older than `pid9`!)
        # ALSO accepts `POST /challenge` (`HTTP 202 queued`) after the restart!
        dmn_proc.terminate()
        try:
            dmn_proc.wait(timeout=15)
        except Exception:
            dmn_proc.kill()
        st_old_ch, doc_old_ch = _http_json(
            "POST", f"{base_url}/v1/proofs/{oldest_aw_pid}/challenge",
            {"c_pre": oldest_aw_cpre, "c_ext": "ee" * 32},
        )
        _require(
            st_old_ch == 202 and doc_old_ch.get("status") == "queued",
            f"Oldest retained awaiting receipt failed post-restart challenge: {st_old_ch} {doc_old_ch}",
        )
        vr9["oldest_retained_receipt_challenged_http_202"] = True
        vr9["concurrent_shutdown_request_outcome"] = (
            "acknowledged_200_and_survived_428" if inflight_ack else inflight_status_box[0]
        )
        results["live_api_scenarios"]["S9_post_restart_challenge_durability"] = vr9
        results["protocol_security_checks"]["post_restart_challenge_recovery_verified"] = True
        print(f"[C2] S9 post-restart challenge durability ({len(pre_aw_entries)} retained receipts incl. oldest) VERIFIED <=3s (prove={vr9['prove_s']}s)!", flush=True)

    finally:
        if dmn_proc is not None and dmn_proc.poll() is None:
            dmn_proc.terminate()
            try:
                dmn_proc.wait(timeout=15)
            except Exception:
                dmn_proc.kill()
        if srv_proc.poll() is None:
            srv_proc.terminate()
            try:
                srv_proc.wait(timeout=90)
            except Exception:
                srv_proc.kill()
        srv_log_f.close()
        dmn_log_f.close()

    # --- Scenario S7 (`R2-#6` & `R2-#10b`): White-Box JSON Schema Forgery (`"[]"` in `enum` but violating `minItems: 1`) ---
    cli_desc_file = args.work_dir / "client_pinned_desc.bin"
    cli_desc_file.write_bytes(client.desc_bytes)
    s7_code = f"""
import gc, json, pickle, sys, torch
from pathlib import Path
for p in ({json.dumps(str(REPO_ROOT))}, {json.dumps(str(REPO_ROOT / "prover"))}, {json.dumps(str(REPO_ROOT / "serve"))}, {json.dumps(str(REPO_ROOT / "verifier" / "python"))}):
    if p not in sys.path:
        sys.path.insert(0, p)
from transformers import AutoTokenizer
from prover.fpn_prover.backend import cuda_engine as CE, field_gpu as FG
from prover.fpn_prover.runtime import full_model_commit as FMC, full_trace_commit as FTC, full_witness as FW, json_dfa as JD
from benchmarks.prover.bench_c1_full_model_rtx6000d import load_r32_hf_model, make_statement_and_st_words, prove_whitebox_and_check_rejection

model_dir = Path({json.dumps(str(args.model))})
store_dir = Path({json.dumps(str(store_dir))})
cli_desc_bytes = Path({json.dumps(str(cli_desc_file))}).read_bytes()
cli_root_bytes = bytes.fromhex({json.dumps(client.circuit_root.hex())})
tok = AutoTokenizer.from_pretrained(str(model_dir))
tok_bytes = JD.token_bytes_from_hf_tokenizer(tok)

with open(store_dir / "model_commitment_v3.pkl", "rb") as f:
    mc_loaded = pickle.load(f)
B_gpu = FG.GpuBackend()
cli_env = __import__('prover.fpn_prover.runtime.profile', fromlist=['x']).public_env()
strict_schema = {{"type": "array", "items": {{"type": "boolean"}}, "enum": [[], [True], [True, False]], "minItems": 1, "maxItems": 2}}
cli_sdfa = JD.compile_json_schema_dfa(strict_schema, q_max=255)
cli_dtree, cli_nq, _, cli_acc = JD.build_schema_dfa_merkle_tree(cli_env, cli_sdfa, tok_bytes, B=B_gpu)

empty_arr_toks = [int(x) for x in tok.encode("[]", add_special_tokens=False)]
stop_t = [int(mc_loaded.geom.eos_id)]
m_tmp = load_r32_hf_model(model_dir, "cuda")
p_tmp = list(mc_loaded.sys_tokens) + tok.encode("Answer:", add_special_tokens=False)
tc_bad_sch = FW.record_hf_causal_lm_trace(m_tmp, cli_env, mc_loaded, prompt_ids=p_tmp, gen_tokens=empty_arr_toks + stop_t, B=B_gpu)
del m_tmp; gc.collect(); torch.cuda.empty_cache()

stmt_bad_sch, nst_bad = make_statement_and_st_words(
    cli_env, mc_loaded, tc_bad_sch, tuple(int(x) for x in cli_dtree.root),
    req_tokens=p_tmp[len(mc_loaded.sys_tokens):], cot_tokens=[], vis_tokens=empty_arr_toks, stop_tokens=stop_t,
    finish_reason=0, max_tokens=8, dfa_active=1, B=B_gpu,
)
wit_bad_sch = FW.extract_welded_witness(
    cli_env, stmt_bad_sch, mc_loaded, tc_bad_sch, cli_dtree,
    cot_tokens=[], stop_tokens=stop_t, next_st_words=nst_bad, dfa_next_q=cli_nq, dfa_accept_after=cli_acc, B=B_gpu,
)
res_s7 = prove_whitebox_and_check_rejection(
    "S7_empty_array_in_enum_violating_minItems_1_forgery", cli_env, stmt_bad_sch, wit_bad_sch, CE.CudaEngine(),
    expected_desc=cli_desc_bytes, expected_circuit_root=cli_root_bytes,
)
print("FPN_S7_JSON:" + json.dumps(res_s7))
"""
    s7_proc = subprocess.run([sys.executable, "-c", s7_code], capture_output=True, text=True, timeout=1800, env=_GPU_CHILD_ENV)
    _require(s7_proc.returncode == 0, f"S7 subprocess failed:\n{s7_proc.stdout[-1000:]}\n{s7_proc.stderr[-1000:]}")
    res_s7 = next(json.loads(ln[len("FPN_S7_JSON:"):]) for ln in reversed(s7_proc.stdout.splitlines()) if ln.startswith("FPN_S7_JSON:"))
    _require(
        res_s7["rejected"] and res_s7.get("rust_wasm_and_python_agreed_reject") is True and res_s7["verifier_msg"].startswith("REJECTED:"),
        f"minItems=1 violating '[]' MUST be rejected across Rust+WASM+Python: {res_s7}",
    )
    results["live_api_scenarios"]["S7_negative_schema_violation_rejected"] = res_s7
    print(f"[C2] S7 white-box '[]' forgery against compound enum+minItems=1 REJECTED across Rust+WASM+Python! ({res_s7['verifier_msg'][:80]})", flush=True)

    http_tps = results["throughput_bench"]["live_http_server_cpre"]["gen_tok_per_s"]
    cap_ret_pct = round((cap_tps / base_tps) * 100.0, 2)
    cap_deg_pct = round((1.0 - cap_tps / base_tps) * 100.0, 2)
    full_deg_pct = round((1.0 - full_tps / base_tps) * 100.0, 2)
    http_deg_pct = round((1.0 - http_tps / base_tps) * 100.0, 2)
    max_rec_b = results["throughput_bench"]["fpn_full_online_cpre"]["max_receipt_bytes"]
    _require(max_rec_b <= 1024, f"Receipt bytes {max_rec_b} > 1024 B gate!")

    results["summary"] = {
        "cudagraph_enabled": True,
        "enforce_eager": False,
        "enable_prefix_caching": True,
        "offline_release_manifest_pinning_enforced": True,
        "post_commit_c_ext_enforced": True,
        "zero_trust_client_pinning_enforced": True,
        "multiturn_zero_cot_disclosure": True,
        "constant_state_blob_bytes": SS.STATE_BLOB_FIXED_BYTES,
        "all_verifiers_under_3s": True,
        "stock_r32_tok_per_s": base_tps,
        "fpn_capture_tok_per_s": cap_tps,
        "fpn_full_online_cpre_tok_per_s": full_tps,
        "live_http_server_cpre_tok_per_s": http_tps,
        "capture_only_retention_pct": cap_ret_pct,
        "full_online_cpre_retention_pct": full_ret_pct,
        "live_http_server_cpre_retention_pct": http_ret_pct,
        "capture_only_degradation_pct": cap_deg_pct,
        "full_online_cpre_degradation_pct": full_deg_pct,
        "live_http_server_cpre_degradation_pct": http_deg_pct,
        "full_online_slowdown_overhead_pct": slowdown_overhead_pct,
        "live_http_slowdown_overhead_pct": http_slowdown_overhead_pct,
        "max_online_receipt_bytes": max_rec_b,
        "all_live_scenarios_verified": True,
        "schema_forgery_rejected": True,
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    print(
        f"[C2] ALL GATES PASSED (online retention={full_ret_pct}% >= 50%, slowdown={slowdown_overhead_pct}% <= 100%) -> wrote {args.out}",
        flush=True,
    )


if __name__ == "__main__":
    main()
