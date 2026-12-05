#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C1 End-to-End GPU Benchmark & 14-Case Cheating Matrix on RTX 6000D.

Verifies the C1 full-checkpoint commitment and welded circuit gates on real HuggingFace checkpoints with the complete
attack matrix on the PRIMARY model (`--primary`, configurable via `FPN_MODEL_ROOT`) and a SMALL impersonator
(`--small`, default `Qwen3-0.6B`), ZERO partial-checkpoint shortcuts, ZERO `eos_id` / `n_cot` public leaks, and strict
`<= 3.0 s` verification across ALL THREE independent verifiers (Rust CLI, WASM32, Detached Python), all against the
ONE unified circuit's `circuit_root` compiled independently from the public profile:

  1. 100% Leaf-Manifest Checkpoint Reconciliation (`verify_leaf_manifest_against_safetensors`) of both checkpoints
     (`0` gaps, `0` overlaps against every tensor in `safetensors`).
  2. Honest End-to-End Inference + `8 MiB FPN2` Proof (`Q = 128`, `DESC_VERSION_V2 = 2`) + Tri-Verifier:
     - PRIMARY (EOS finish, private `stop_tokens = [eos_id]`, 0 `eos_id` in `pub.bin`) -> VERIFIED (`<= 3.0 s`);
     - PRIMARY (early `tool_use` finish, private `stop_tokens = [tool_end_id]`) -> VERIFIED (`<= 3.0 s`);
     - SMALL (EOS finish) -> VERIFIED, sharing the BYTE-IDENTICAL `desc.bin` & `circuit_root`.
  3. 12-Attack Genuine Self-Consistent Real-Attacker Cheating Matrix (100% Verifier Rejection Required):
     - Every white-box attack (`Z.FORCE = True`) MUST compile a full `8 MiB FPN2` container
       (any unexpected prover exception FAILS the benchmark!) and be REJECTED by BOTH Rust CLI
       (`fpn-verify`) and Detached Python (`fpn_verify_ref`).
     - Every altered-model run retains the altered model's OWN natural terminal outcome (`stop`
       if it naturally emitted `eos_id`, else `length` — NEVER harness-appended `eos_id`!):
         (A1) Cross-model swap (SMALL answering under the PRIMARY's `model_id`)
         (A2) Same-architecture checkpoint substitution
         (A3a) Isolated `int4` quantization on `self_attn.k_proj` ONLY
         (A3b) Isolated `int4` quantization on `self_attn.v_proj` ONLY
         (A3c) Isolated `int4` quantization on `self_attn.o_proj` ONLY
         (A3d) Isolated `int4` quantization on `mlp.up_proj` ONLY
         (A3e) Isolated `int4` quantization on `mlp.down_proj` ONLY
         (A5) Middle-50% layer skipping (`layers L/4..3L/4-1` bypassed, remaining layers + `lm_head` run honestly)
         (A6) 50% prompt context truncation / prefix KV eviction (`first 50%` of prompt evicted)
         (A7) Hidden `sys_tokens` tampering
         (A8) Visible reply token splicing (`stmt.vis_tokens` tampered against valid proof)
         (A9) Public request token tampering (`stmt.req_tokens` tampered against valid proof)
"""
from __future__ import annotations

import argparse
import atexit
import copy
import gc
import json
import math
import os
import resource
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "prover", REPO_ROOT / "serve", REPO_ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_verify_ref import relation2 as VR2  # noqa: E402
from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.backend import field_gpu as FG  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402
from prover.fpn_prover.runtime import profile as PROFILE  # noqa: E402
from prover.fpn_prover.runtime import unified_trace as UT  # noqa: E402

VERIFIER_GATE_MS = 3000.0
_WASM_CACHE: dict[str, tuple] = {}
atexit.register(_WASM_CACHE.clear)


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _rss_gib() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    return float(ru) / float(1 << 30) if sys.platform == "darwin" else float(ru) / float(1 << 20)


def _vram_peak_gib() -> float:
    return float(torch.cuda.max_memory_allocated()) / float(1 << 30) if torch.cuda.is_available() else 0.0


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


def _verify_wasm(
    art,
    stmt: FTC.FullInferenceStatement,
    *,
    expected_desc: bytes | None = None,
    expected_circuit_root: bytes | None = None,
) -> tuple[bool, float, str]:
    """Verify `(proof.fpn2, desc.bin, pub.bin)` strictly inside a detached, isolated CPU subprocess
    (`CUDA_VISIBLE_DEVICES=""`, `PYTHONPATH=""`, `cwd="/tmp"`, zero prover/GPU imports; timer includes
    module load + linear-memory input copy + `fpn_verify_relation2_pub_wasm` execution)."""
    wasm_path = REPO_ROOT / "core" / "wasm" / "target" / "wasm32-unknown-unknown" / "release" / "fpn_wasm.wasm"
    wasm_mjs = REPO_ROOT / "core" / "wasm" / "fpn_verify.mjs"
    if not wasm_path.exists():
        return False, 0.0, f"missing {wasm_path}"
    pub_bytes = stmt.public_inputs_bytes()
    desc_bytes = bytes(expected_desc) if expected_desc is not None else bytes(art.desc)
    c_root = bytes(expected_circuit_root) if expected_circuit_root is not None else bytes(art.circuit_root)
    s_dig = bytes(stmt.digest())
    clean_env = {
        "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
        "HOME": os.environ.get("HOME", "/tmp"),
        "CUDA_VISIBLE_DEVICES": "",
        "PYTHONPATH": "",
    }

    with tempfile.TemporaryDirectory(prefix="fpn_c1_wasm_") as td:
        td_p = Path(td)
        p_desc, p_pub, p_prf = td_p / "desc.bin", td_p / "pub.bin", td_p / "proof.bin"
        p_desc.write_bytes(desc_bytes)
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
    pp = _put(p_prf)
    dp = _put(p_desc)
    ip = _put(p_pub)
    rp = _put(c_root)
    sp = _put(s_dig)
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


def load_r32_hf_model(model_dir: Path, device: str = "cuda"):
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    model = AutoModelForCausalLM.from_pretrained(
        str(model_dir), dtype=torch.bfloat16, attn_implementation="sdpa",
    ).to(device)
    model.eval()
    return model


def greedy_generate_tokens(model, prompt_ids: list[int], n_new: int, stop_id: int | None = None) -> list[int]:
    device = next(model.parameters()).device
    seq = list(prompt_ids)
    emitted: list[int] = []
    with torch.no_grad():
        for _ in range(n_new):
            inp = torch.tensor([seq], device=device, dtype=torch.long)
            logits = model(inp, use_cache=False).logits[0, -1, :]
            logits[0] = float("-inf")
            nxt = int(torch.argmax(logits).item())
            emitted.append(nxt)
            seq.append(nxt)
            if stop_id is not None and nxt == int(stop_id):
                break
    return emitted


def split_natural_outcome(
    raw_gen: list[int],
    *,
    n_cot: int,
    eos_id: int,
    tool_end_id: int,
) -> tuple[list[int], list[int], list[int], int, int, int]:
    """Classify an altered or honest model's OWN natural terminal outcome WITHOUT appending fake EOS!
    Returns `(cot_tokens, vis_tokens, stop_tokens, finish_reason, max_tokens, dfa_active)`."""
    if not raw_gen:
        return [], [], [], 1, 0, 0
    if raw_gen[-1] == int(eos_id):
        body = raw_gen[:-1]
        c_len = min(n_cot, len(body))
        cot_t, vis_t = body[:c_len], body[c_len:]
        return cot_t, vis_t, [int(eos_id)], 0, len(vis_t) + 16, 0
    if raw_gen[-1] == int(tool_end_id):
        body = raw_gen[:-1]
        c_len = min(n_cot, len(body))
        cot_t, vis_t = body[:c_len], body[c_len:]
        return cot_t, vis_t, [int(tool_end_id)], 2, len(vis_t) + 16, 0
    c_len = min(n_cot, len(raw_gen))
    cot_t, vis_t = raw_gen[:c_len], raw_gen[c_len:]
    return cot_t, vis_t, [], 1, len(vis_t), 0


def make_statement_and_st_words(
    env: FTC.FullInferenceEnvelope,
    model_com: FMC.MoEModelCommitment,
    trace_com: FTC.FullTraceCommitment,
    dfa_root: tuple[int, int, int, int],
    *,
    req_tokens: list[int],
    cot_tokens: list[int],
    vis_tokens: list[int],
    stop_tokens: list[int],
    finish_reason: int,
    max_tokens: int,
    dfa_active: int = 1,
    B=None,
) -> tuple[FTC.FullInferenceStatement, np.ndarray]:
    st_prev_b = bytes(32)
    st_prev_fp4 = FTC.FullInferenceStatement._bytes32_to_fp4(st_prev_b)
    rd2 = (
        int.from_bytes(FTC.hash_token_seq(req_tokens)[0:8], "little") % FMC.P,
        int.from_bytes(FTC.hash_token_seq(req_tokens)[8:16], "little") % FMC.P,
    )
    vd2 = (
        int.from_bytes(FTC.hash_token_seq(vis_tokens)[0:8], "little") % FMC.P,
        int.from_bytes(FTC.hash_token_seq(vis_tokens)[8:16], "little") % FMC.P,
    )
    next_hist = list(req_tokens) + list(cot_tokens) + list(vis_tokens) + list(stop_tokens)
    st_new_fp4, next_st_w = FTC.compute_st_new_fp4(
        st_prev_fp4, model_com.model_id, trace_com.trace_root, dfa_root,
        req_horner_digest_fp2=rd2, vis_horner_digest_fp2=vd2,
        n_req=len(req_tokens), n_vis=len(vis_tokens),
        finish_reason=finish_reason, max_tokens=max_tokens,
        temperature_scaled=0, top_p_scaled=1048576, dfa_active=dfa_active,
        hist_blocks=env.hist_blocks, next_hist_tokens=next_hist, return_words=True, B=B,
    )
    stmt = FTC.FullInferenceStatement(
        challenge_mode=1,
        model_id=model_com.model_id,
        trace_root=trace_com.trace_root,
        dfa_root=dfa_root,
        st_prev=st_prev_b,
        st_new=FTC.FullInferenceStatement._root_bytes(st_new_fp4),
        nonce_c=bytes.fromhex("20261127" * 4),
        nonce_s=bytes.fromhex("99887766" * 4),
        req_tokens=req_tokens,
        vis_tokens=vis_tokens,
        finish_reason=finish_reason,
        max_tokens=max_tokens,
        temperature_scaled=0,
        top_p_scaled=1048576,
        dfa_active=dfa_active,
        dfa_init_state=0,
        c_ext=bytes.fromhex("c1f011ee" * 8),
    )
    return stmt, next_st_w


def quantize_linear_int4_inplace(linear_mod: torch.nn.Linear, group_size: int = 1024) -> None:
    """Genuine symmetric groupwise `int4` (`[-7, +7]`) weight replacement in-place on GPU."""
    with torch.no_grad():
        w = linear_mod.weight.detach().float()
        out_d, in_d = w.shape
        if in_d % group_size == 0:
            wg = w.reshape(out_d, in_d // group_size, group_size)
            mx = wg.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = mx / 7.0
            wq = (torch.round(wg / sc).clamp(-7, 7) * sc).reshape(out_d, in_d)
        else:
            mx = w.abs().amax(dim=-1, keepdim=True).clamp(min=1e-8)
            sc = mx / 7.0
            wq = torch.round(w / sc).clamp(-7, 7) * sc
        linear_mod.weight.copy_(wq.to(linear_mod.weight.dtype))


def prove_whitebox_and_check_rejection(
    name: str,
    env: FTC.FullInferenceEnvelope,
    stmt: FTC.FullInferenceStatement,
    wit: FW.FullInferenceWitness,
    eng,
    *,
    expected_desc: bytes | None = None,
    expected_circuit_root: bytes | None = None,
    check_all_mk: bool = True,
) -> dict:
    """Compile a REAL `8 MiB FPN2` container under `Z.FORCE = True` and require ALL THREE verifiers
    (Rust CLI, WASM32, and Detached Python) to REJECT it against the envelope-pinned `(expected_desc,
    expected_circuit_root)` with cryptographic `E_*` codes."""
    from prover.fpn_prover.backend import field as F_cpu, relation2 as R2
    import tests.audit.test_llm_v3_soundness_audit as SA

    if expected_desc is None or expected_circuit_root is None:
        expected_desc, expected_circuit_root = LV3.compile_llm_v3_descriptor_and_root(env)

    t0 = time.perf_counter()
    old_f = Z.FORCE
    Z.FORCE = True
    Z.VIOLATIONS.clear()
    violated_tags: list[str] = []
    merkle_violated_tags_all_nv: list[str] = []
    mk_counts = [0, 0]  # [evaluated, total]
    orig_prove = R2.prove_relation2_multiphase

    def _spy_and_prove(cir, phase_plan, challenge_atoms, *a, **kw):
        # Evaluate ALL `.mk.` Merkle path equations AND ALL arithmetic/semantic/padding zero checks across
        # EVERY `nv` (zero `nv` cutoff; skipping only internal `PoseRegion` S-box round identities `tg == "poseidon2"`
        # which `PoseRegion` populates honestly from `inputs`)!
        for nv, zlist in sorted(cir.zeros.items()):
            n_r = 1 << nv
            for ex, tg in zlist:
                if tg == "poseidon2":
                    continue
                is_mk = ".mk." in tg
                if is_mk:
                    mk_counts[1] += 1
                if (not (is_mk and check_all_mk)) and len(violated_tags) >= 8:
                    continue
                res = SA._try_eval_scalar_ex(ex, nv, n_r)
                if is_mk:
                    if res is None:
                        raise RuntimeError(f"Unevaluable .mk. Merkle equation {tg} at nv={nv}")
                    mk_counts[0] += 1
                if res is not None and np.any(res != 0):
                    if is_mk and len(merkle_violated_tags_all_nv) < 8:
                        merkle_violated_tags_all_nv.append(f"zero:{tg}")
                    if len(violated_tags) < 8:
                        violated_tags.append(f"zero:{tg}")
            if not check_all_mk and len(violated_tags) >= 8:
                break
        if len(violated_tags) < 8:
            # Evaluate compact Phase-10 `sumzero` checks (`nv <= 16`) on a deterministic diagnostic challenge
            # while restoring `.value` / `.vals` before `orig_prove` runs!
            saved_ch = {k: at.value for k, at in challenge_atoms.items()}
            pub_atoms = kw.get("public_horner_atoms") or []
            saved_pa = [pa.value for pa in pub_atoms]
            ph10_vecs = [v for v in cir.vecs if v.phase == 10]
            saved_p10 = [v.vals for v in ph10_vecs]
            try:
                chs = [[(111111, 222222, 333333), (444444, 555555, 666666), (777777, 888888, 999999), (123456, 654321, 135791)]]
                for (p_i, c_i), at in challenge_atoms.items():
                    if p_i < len(chs) and c_i < len(chs[p_i]):
                        at.value = chs[p_i][c_i]
                pub_seqs = kw.get("public_seqs") or []
                for pa in pub_atoms:
                    r_ch = chs[pa.phase][pa.ch_idx]
                    acc = F_cpu.ZERO
                    for tk in pub_seqs[pa.seq_idx]:
                        acc = F_cpu.hadd(F_cpu.hmul(acc, r_ch), F_cpu.hf(int(tk) % F_cpu.P))
                    pa.value = acc
                for _ph, _nch, fill_fn in phase_plan:
                    if fill_fn is not None:
                        fill_fn(cir, chs)
                for nv_s, slist in sorted(cir.sums.items()):
                    # P256 (`m_emb = 256`, `k_tile = 4096`) puts the EMB row binding above 2^20 rows: evaluate up to
                    # nv = 24 while nothing has been isolated yet (diagnostic only; the verdict is the verifiers')
                    if nv_s > 24 or (nv_s > 16 and len(violated_tags) > 0):
                        continue
                    for ex_s, _eqv, tg_s in slist:
                        if np.any(SA._eval_fp3_sumzero_nonzero(ex_s, nv_s, 1 << nv_s) != 0):
                            violated_tags.append(f"sumzero:{tg_s}")
                            if len(violated_tags) >= 8:
                                break
                    if len(violated_tags) >= 8:
                        break
            finally:
                for k, v_old in saved_ch.items():
                    challenge_atoms[k].value = v_old
                for pa, v_old in zip(pub_atoms, saved_pa):
                    pa.value = v_old
                for v_obj, v_old in zip(ph10_vecs, saved_p10):
                    v_obj.vals = v_old
        kw.setdefault("_allow_k1_under_force", True)
        return orig_prove(cir, phase_plan, challenge_atoms, *a, **kw)

    R2.prove_relation2_multiphase = _spy_and_prove
    try:
        art = LV3.compile_and_prove_llm_v3(env, stmt, wit, engine=eng, queries=128)
        viols = list(Z.VIOLATIONS)
    finally:
        R2.prove_relation2_multiphase = orig_prove
        Z.FORCE = old_f

    _require(len(art.container) == 8 * 1024 * 1024, f"{name}: unexpected container size {len(art.container)}")
    _require(art.desc == expected_desc and art.circuit_root == expected_circuit_root, f"{name}: static circuit_root mismatch!")
    ok_both, v_msg, t_rs_ms, t_py_ms = LV3.verify_llm_v3_dual(
        art, stmt, expected_desc=expected_desc, expected_circuit_root=expected_circuit_root,
    )
    ok_wasm, t_wasm_ms, wasm_msg = _verify_wasm(
        art, stmt, expected_desc=expected_desc, expected_circuit_root=expected_circuit_root,
    )
    dt = time.perf_counter() - t0
    rejected = (not ok_both) and (not ok_wasm) and v_msg.startswith("REJECTED:") and wasm_msg.startswith("REJECTED:")
    return {
        "attack": name,
        "rejected": bool(rejected),
        "independent_circuit_root_pinned": True,
        "proof_bytes": len(art.container),
        "rust_and_python_agreed_reject": bool((not ok_both) and v_msg.startswith("REJECTED:")),
        "wasm_rejected": bool((not ok_wasm) and wasm_msg.startswith("REJECTED:")),
        "rust_wasm_and_python_agreed_reject": bool(rejected),
        "verifier_msg": v_msg[:240],
        "wasm_verifier_msg": wasm_msg[:240],
        "violated_constraint_tags": violated_tags,
        "merkle_violated_tags_all_nv": merkle_violated_tags_all_nv,
        "merkle_equations_evaluated": mk_counts[0],
        "merkle_equations_total": mk_counts[1],
        "zero_merkle_violations_verified_all_nv": (mk_counts[1] > 0 and mk_counts[0] == mk_counts[1] and len(merkle_violated_tags_all_nv) == 0),
        "rust_verify_ms": round(t_rs_ms, 2),
        "wasm_verify_ms": round(t_wasm_ms, 2),
        "python_verify_ms": round(t_py_ms, 2),
        "prover_violations_logged": len(viols),
        "elapsed_s": round(dt, 3),
    }


def record_kv_evicted_trace(
    model,
    env: FTC.FullInferenceEnvelope,
    model_com: FMC.MoEModelCommitment,
    *,
    prompt_ids: list[int],
    evict_prefix_len: int,
    n_cot: int,
    n_new: int,
    eos_id: int,
    tool_end_id: int,
    B,
) -> tuple[list[int], list[int], list[int], int, int, int, FTC.FullTraceCommitment]:
    """Genuinely execute `model` on ONLY `prompt_ids[evict_prefix_len:]` (retaining its OWN natural outcome!)."""
    kept_prompt = prompt_ids[evict_prefix_len:]
    raw_gen = greedy_generate_tokens(model, kept_prompt, n_new, stop_id=eos_id)
    cot_toks, vis_toks, stop_toks, fin_r, max_t, dfa_act = split_natural_outcome(
        raw_gen, n_cot=n_cot, eos_id=eos_id, tool_end_id=tool_end_id,
    )
    gen_toks = cot_toks + vis_toks + stop_toks

    geom = model_com.geom
    nL = geom.n_layers
    hd = geom.head_dim
    device = next(model.parameters()).device
    kept_exec = list(kept_prompt) + list(gen_toks[:-1])
    T_kept = len(kept_exec)

    cap_in = [None] * nL
    cap_post = [None] * nL
    cap_qr, cap_kr, cap_vr = [None] * nL, [None] * nL, [None] * nL
    cap_oi, cap_oo = [None] * nL, [None] * nL
    cap_gt, cap_up, cap_di, cap_do = [None] * nL, [None] * nL, [None] * nL, [None] * nL
    cap_fin = [None, None]
    hooks = []
    for li, layer in enumerate(model.model.layers):
        def _hk_in(_m, a, out, i=li):
            cap_in[i] = (a[0][0].detach().float().cpu().numpy(), out[0].detach().float().cpu().numpy())
        def _hk_post(_m, a, out, i=li):
            cap_post[i] = (a[0][0].detach().float().cpu().numpy(), out[0].detach().float().cpu().numpy())
        def _hk_q(_m, _a, out, i=li):
            cap_qr[i] = out[0].detach().float().cpu().numpy()
        def _hk_k(_m, _a, out, i=li):
            cap_kr[i] = out[0].detach().float().cpu().numpy()
        def _hk_v(_m, _a, out, i=li):
            cap_vr[i] = out[0].detach().float().cpu().numpy()
        def _hk_o(_m, a, out, i=li):
            cap_oi[i] = a[0][0].detach().float().cpu().numpy()
            cap_oo[i] = out[0].detach().float().cpu().numpy()
        def _hk_g(_m, _a, out, i=li):
            cap_gt[i] = out[0].detach().float().cpu().numpy()
        def _hk_u(_m, _a, out, i=li):
            cap_up[i] = out[0].detach().float().cpu().numpy()
        def _hk_d(_m, a, out, i=li):
            cap_di[i] = a[0][0].detach().float().cpu().numpy()
            cap_do[i] = out[0].detach().float().cpu().numpy()
        hooks.extend([
            layer.input_layernorm.register_forward_hook(_hk_in),
            layer.post_attention_layernorm.register_forward_hook(_hk_post),
            layer.self_attn.q_proj.register_forward_hook(_hk_q),
            layer.self_attn.k_proj.register_forward_hook(_hk_k),
            layer.self_attn.v_proj.register_forward_hook(_hk_v),
            layer.self_attn.o_proj.register_forward_hook(_hk_o),
            layer.mlp.gate_proj.register_forward_hook(_hk_g),
            layer.mlp.up_proj.register_forward_hook(_hk_u),
            layer.mlp.down_proj.register_forward_hook(_hk_d),
        ])

    def _hk_fin(_m, a, out):
        cap_fin[0] = a[0][0].detach().float().cpu().numpy()
        cap_fin[1] = out[0].detach().float().cpu().numpy()
    hooks.append(model.model.norm.register_forward_hook(_hk_fin))
    import torch.nn.functional as F_nn
    cap_sdpa = []
    orig_sdpa = F_nn.scaled_dot_product_attention

    def _cap_sdpa_ev(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        k_eff = k.repeat_interleave(q.size(1) // k.size(1), dim=1) if (enable_gqa and q.size(1) != k.size(1)) else k
        v_eff = v.repeat_interleave(q.size(1) // v.size(1), dim=1) if (enable_gqa and q.size(1) != v.size(1)) else v
        out, lse_k, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k_eff, v_eff, dropout_p=dropout_p, is_causal=bool(is_causal) or (attn_mask is not None), return_debug_mask=False, scale=scale,
        )
        cap_sdpa.append((
            q[0].detach().permute(1, 0, 2).float().cpu().numpy(),
            k[0].detach().permute(1, 0, 2).float().cpu().numpy(),
            lse_k[0].detach().permute(1, 0).float().cpu().numpy(),
        ))
        return out

    F_nn.scaled_dot_product_attention = _cap_sdpa_ev
    try:
        with torch.no_grad():
            out_m = model(torch.tensor([kept_exec], device=device, dtype=torch.long), use_cache=False)
            logits_gen = out_m.logits[0, len(kept_prompt) - 1:, :].float().cpu().numpy()
    finally:
        F_nn.scaled_dot_product_attention = orig_sdpa
        for hk in hooks:
            hk.remove()

    def _pad_front(arr: np.ndarray) -> np.ndarray:
        return np.concatenate([np.repeat(arr[0:1], evict_prefix_len, axis=0), arr], axis=0)

    qp_full = [_pad_front(cap_sdpa[li][0]) for li in range(nL)]
    kp_full = [_pad_front(cap_sdpa[li][1]) for li in range(nL)]
    lse_full = [_pad_front(cap_sdpa[li][2]) for li in range(nL)]

    h_in_full = [_pad_front(cap_in[li][0]) for li in range(nL)] + [_pad_front(cap_fin[0])]
    emb_np = model.model.embed_tokens.weight.detach().float().cpu().numpy()
    h_in_full[0][:evict_prefix_len] = emb_np[np.asarray(prompt_ids[:evict_prefix_len], dtype=np.int64)]

    n_gen = len(gen_toks)
    gen_logits_f32 = np.array([float(logits_gen[g, int(gen_toks[g])]) for g in range(n_gen)], dtype=np.float32)
    tc_bad = UT.trace_from_forward_tensors(
        env, model_com,
        n_prompt=len(prompt_ids), gen_tokens=gen_toks,
        h_in_f32=h_in_full,
        x_attn_f32=[_pad_front(cap_in[li][1]) for li in range(nL)],
        q_raw_f32=[_pad_front(cap_qr[li]) for li in range(nL)],
        k_raw_f32=[_pad_front(cap_kr[li]) for li in range(nL)],
        v_raw_f32=[_pad_front(cap_vr[li]) for li in range(nL)],
        q_post_f32=qp_full, k_post_f32=kp_full,
        o_attn_f32=[_pad_front(cap_oi[li]) for li in range(nL)],
        lse_nat_f32=lse_full,
        o_proj_f32=[_pad_front(cap_oo[li]) for li in range(nL)],
        h_mid_f32=[_pad_front(cap_post[li][0]) for li in range(nL)],
        x_mlp_f32=[_pad_front(cap_post[li][1]) for li in range(nL)],
        gate_f32=[_pad_front(cap_gt[li]) for li in range(nL)],
        up_f32=[_pad_front(cap_up[li]) for li in range(nL)],
        a_mlp_f32=[_pad_front(cap_di[li]) for li in range(nL)],
        down_f32=[_pad_front(cap_do[li]) for li in range(nL)],
        x_final_gen_f32=cap_fin[1][len(kept_prompt) - 1:],
        gen_logits_f32=gen_logits_f32,
        B=B,
    )
    return cot_toks, vis_toks, stop_toks, fin_r, max_t, dfa_act, tc_bad


def record_cross_model_padded_trace(
    model_small,
    env: FTC.FullInferenceEnvelope,
    mc_small: FMC.MoEModelCommitment,
    mc_target: FMC.MoEModelCommitment,
    *,
    prompt_ids: list[int],
    gen_tokens: list[int],
    B,
) -> FTC.FullTraceCommitment:
    """Genuinely execute `model_small` (`Qwen3-0.6B`) and embed its real activations into `mc_target`'s
    (`Qwen3-4B`) geometry so `extract_welded_witness(..., mc_target, ...)` produces 100% valid `4B`
    weight/cfg/norm/rope/embed/lm_head Merkle openings — forcing `A1` to be caught by the welded
    Transformer computation constraints rather than mismatched Merkle paths!"""
    gs = mc_small.geom
    gt = mc_target.geom
    hd = gs.head_dim
    device = next(model_small.parameters()).device
    exec_ids = list(prompt_ids) + (list(gen_tokens[:-1]) if len(gen_tokens) > 0 else [])
    T = len(exec_ids)

    cap_in = [None] * gs.n_layers
    cap_post = [None] * gs.n_layers
    cap_qr, cap_kr, cap_vr = [None] * gs.n_layers, [None] * gs.n_layers, [None] * gs.n_layers
    cap_oi, cap_oo = [None] * gs.n_layers, [None] * gs.n_layers
    cap_gt, cap_up, cap_di, cap_do = [None] * gs.n_layers, [None] * gs.n_layers, [None] * gs.n_layers, [None] * gs.n_layers
    cap_fin = [None, None]
    hooks = []
    for li, layer in enumerate(model_small.model.layers):
        def _hk_in(_m, a, out, i=li):
            cap_in[i] = (a[0][0].detach().float().cpu().numpy(), out[0].detach().float().cpu().numpy())
        def _hk_post(_m, a, out, i=li):
            cap_post[i] = (a[0][0].detach().float().cpu().numpy(), out[0].detach().float().cpu().numpy())
        def _hk_q(_m, _a, out, i=li):
            cap_qr[i] = out[0].detach().float().cpu().numpy()
        def _hk_k(_m, _a, out, i=li):
            cap_kr[i] = out[0].detach().float().cpu().numpy()
        def _hk_v(_m, _a, out, i=li):
            cap_vr[i] = out[0].detach().float().cpu().numpy()
        def _hk_o(_m, a, out, i=li):
            cap_oi[i] = a[0][0].detach().float().cpu().numpy()
            cap_oo[i] = out[0].detach().float().cpu().numpy()
        def _hk_g(_m, _a, out, i=li):
            cap_gt[i] = out[0].detach().float().cpu().numpy()
        def _hk_u(_m, _a, out, i=li):
            cap_up[i] = out[0].detach().float().cpu().numpy()
        def _hk_d(_m, a, out, i=li):
            cap_di[i] = a[0][0].detach().float().cpu().numpy()
            cap_do[i] = out[0].detach().float().cpu().numpy()
        hooks.extend([
            layer.input_layernorm.register_forward_hook(_hk_in),
            layer.post_attention_layernorm.register_forward_hook(_hk_post),
            layer.self_attn.q_proj.register_forward_hook(_hk_q),
            layer.self_attn.k_proj.register_forward_hook(_hk_k),
            layer.self_attn.v_proj.register_forward_hook(_hk_v),
            layer.self_attn.o_proj.register_forward_hook(_hk_o),
            layer.mlp.gate_proj.register_forward_hook(_hk_g),
            layer.mlp.up_proj.register_forward_hook(_hk_u),
            layer.mlp.down_proj.register_forward_hook(_hk_d),
        ])

    def _hk_fin(_m, a, out):
        cap_fin[0] = a[0][0].detach().float().cpu().numpy()
        cap_fin[1] = out[0].detach().float().cpu().numpy()
    hooks.append(model_small.model.norm.register_forward_hook(_hk_fin))
    import torch.nn.functional as F_nn
    cap_sdpa_s = []
    orig_sdpa = F_nn.scaled_dot_product_attention

    def _cap_sdpa_sm(q, k, v, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None, enable_gqa=False):
        k_eff = k.repeat_interleave(q.size(1) // k.size(1), dim=1) if (enable_gqa and q.size(1) != k.size(1)) else k
        v_eff = v.repeat_interleave(q.size(1) // v.size(1), dim=1) if (enable_gqa and q.size(1) != v.size(1)) else v
        out, lse_k, *_ = torch.ops.aten._scaled_dot_product_flash_attention(
            q, k_eff, v_eff, dropout_p=dropout_p, is_causal=bool(is_causal) or (attn_mask is not None), return_debug_mask=False, scale=scale,
        )
        cap_sdpa_s.append((
            q[0].detach().permute(1, 0, 2).float().cpu().numpy(),
            k[0].detach().permute(1, 0, 2).float().cpu().numpy(),
            lse_k[0].detach().permute(1, 0).float().cpu().numpy(),
        ))
        return out

    F_nn.scaled_dot_product_attention = _cap_sdpa_sm
    try:
        with torch.no_grad():
            out_m = model_small(torch.tensor([exec_ids], device=device, dtype=torch.long), use_cache=False)
            logits_gen = out_m.logits[0, len(prompt_ids) - 1:, :].float().cpu().numpy()
    finally:
        F_nn.scaled_dot_product_attention = orig_sdpa
        for hk in hooks:
            hk.remove()

    def _pad_cols(arr2d: np.ndarray, width_t: int) -> np.ndarray:
        out = np.zeros((arr2d.shape[0], width_t), dtype=np.float32)
        out[:, :min(arr2d.shape[1], width_t)] = arr2d[:, :min(arr2d.shape[1], width_t)]
        return out

    h_in_t, xa_t, qr_t, kr_t, vr_t = [], [], [], [], []
    qp_t, kp_t, oa_t, lse_t = [], [], [], []
    oo_t, hm_t, xm_t, gt_t, up_t, di_t, do_t = [], [], [], [], [], [], []

    for li in range(gt.n_layers):
        if li < gs.n_layers:
            qp, kp, lse_s = cap_sdpa_s[li]

            # heads beyond the target's are dropped, missing ones zero-padded (cross-family impersonation may map a
            # wider engine into a narrower target geometry: the activations stay the impersonator's own)
            nq_c, nkv_c = min(gs.n_q_heads, gt.n_q_heads), min(gs.n_kv_heads, gt.n_kv_heads)
            qp_pad = np.zeros((T, gt.n_q_heads, hd), dtype=np.float32); qp_pad[:, :nq_c, :] = qp[:, :nq_c]
            kp_pad = np.zeros((T, gt.n_kv_heads, hd), dtype=np.float32); kp_pad[:, :nkv_c, :] = kp[:, :nkv_c]
            lse_pad = np.zeros((T, gt.n_q_heads), dtype=np.float32); lse_pad[:, :nq_c] = lse_s[:, :nq_c]
            h_in_t.append(_pad_cols(cap_in[li][0], gt.d_model))
            xa_t.append(_pad_cols(cap_in[li][1], gt.d_model))
            qr_t.append(_pad_cols(cap_qr[li], gt.d_q))
            kr_t.append(_pad_cols(cap_kr[li], gt.d_kv))
            vr_t.append(_pad_cols(cap_vr[li], gt.d_kv))
            qp_t.append(qp_pad)
            kp_t.append(kp_pad)
            oa_t.append(_pad_cols(cap_oi[li], gt.d_q))
            lse_t.append(lse_pad)
            oo_t.append(_pad_cols(cap_oo[li], gt.d_model))
            hm_t.append(_pad_cols(cap_post[li][0], gt.d_model))
            xm_t.append(_pad_cols(cap_post[li][1], gt.d_model))
            di_t.append(_pad_cols(cap_di[li], int(mc_target.layer_meta[li]["d_ffs"])))
            do_t.append(_pad_cols(cap_do[li], gt.d_model))
        else:
            # Identity pass-through across remaining `28..35` layers
            h_last = _pad_cols(cap_fin[0], gt.d_model)
            h_in_t.append(h_last)
            xa_t.append(np.zeros((T, gt.d_model), dtype=np.float32))
            qr_t.append(np.zeros((T, gt.d_q), dtype=np.float32))
            kr_t.append(np.zeros((T, gt.d_kv), dtype=np.float32))
            vr_t.append(np.zeros((T, gt.d_kv), dtype=np.float32))
            qp_t.append(np.zeros((T, gt.n_q_heads, hd), dtype=np.float32))
            kp_t.append(np.zeros((T, gt.n_kv_heads, hd), dtype=np.float32))
            oa_t.append(np.zeros((T, gt.d_q), dtype=np.float32))
            lse_t.append(np.log(np.arange(1, T + 1, dtype=np.float32))[:, None].repeat(gt.n_q_heads, axis=1))
            oo_t.append(np.zeros((T, gt.d_model), dtype=np.float32))
            hm_t.append(h_last)
            xm_t.append(np.zeros((T, gt.d_model), dtype=np.float32))
            di_t.append(np.zeros((T, int(mc_target.layer_meta[li]["d_ffs"])), dtype=np.float32))
            do_t.append(np.zeros((T, gt.d_model), dtype=np.float32))

    h_in_t.append(_pad_cols(cap_fin[0], gt.d_model))
    n_gen = len(gen_tokens)
    gen_logits_f32 = np.array([float(logits_gen[g, int(gen_tokens[g])]) for g in range(n_gen)], dtype=np.float32)
    return UT.trace_from_forward_tensors(
        env, mc_target,
        n_prompt=len(prompt_ids), gen_tokens=gen_tokens,
        h_in_f32=h_in_t, x_attn_f32=xa_t,
        q_raw_f32=qr_t, k_raw_f32=kr_t, v_raw_f32=vr_t,
        q_post_f32=qp_t, k_post_f32=kp_t,
        o_attn_f32=oa_t, lse_nat_f32=lse_t,
        o_proj_f32=oo_t, h_mid_f32=hm_t,
        x_mlp_f32=xm_t, gate_f32=gt_t, up_f32=up_t,
        a_mlp_f32=di_t, down_f32=do_t,
        x_final_gen_f32=_pad_cols(cap_fin[1][len(prompt_ids) - 1:], gt.d_model),
        gen_logits_f32=gen_logits_f32,
        B=B,
    )


def run_altered_model_attack(
    attack_name: str,
    model_alt,
    *,
    env: FTC.FullInferenceEnvelope,
    mc_honest: FMC.MoEModelCommitment,
    dfa_tree_honest,
    dfa_root_honest: tuple[int, int, int, int],
    full_prompt: list[int],
    req_tokens: list[int],
    eng,
    B_gpu,
    expected_desc: bytes | None = None,
    expected_circuit_root: bytes | None = None,
) -> dict:
    """Execute `model_alt` genuinely, retain its OWN natural terminal outcome, build trace & witness,
    prove an `8 MiB FPN2` container under `Z.FORCE=True`, and require Rust+WASM+Python rejection!"""
    raw_gen = greedy_generate_tokens(model_alt, full_prompt, n_new=8, stop_id=mc_honest.geom.eos_id)
    cot_t, vis_t, stop_t, fin_r, max_t, dfa_act = split_natural_outcome(
        raw_gen, n_cot=0, eos_id=mc_honest.geom.eos_id, tool_end_id=mc_honest.geom.tool_end_id,
    )
    gen_all = cot_t + vis_t + stop_t
    tc_alt = FW.record_hf_causal_lm_trace(
        model_alt, env, mc_honest, prompt_ids=full_prompt, gen_tokens=gen_all, B=B_gpu,
    )
    stmt_alt, nst_w = make_statement_and_st_words(
        env, mc_honest, tc_alt, dfa_root_honest,
        req_tokens=req_tokens, cot_tokens=cot_t, vis_tokens=vis_t, stop_tokens=stop_t,
        finish_reason=fin_r, max_tokens=max_t, dfa_active=dfa_act, B=B_gpu,
    )
    wit_alt = FW.extract_welded_witness(
        env, stmt_alt, mc_honest, tc_alt, dfa_tree_honest,
        cot_tokens=cot_t, stop_tokens=stop_t, next_st_words=nst_w, B=B_gpu,
    )
    res = prove_whitebox_and_check_rejection(
        attack_name, env, stmt_alt, wit_alt, eng,
        expected_desc=expected_desc, expected_circuit_root=expected_circuit_root,
    )
    res["natural_finish_reason"] = fin_r
    res["emitted_tokens"] = len(gen_all)
    return res


def assert_tri_verifier_under_3s(case_name: str, rs_ms: float, wasm_ms: float, py_ms: float) -> None:
    for v_nm, ms in (("Rust", rs_ms), ("WASM32", wasm_ms), ("Python", py_ms)):
        _require(
            ms <= VERIFIER_GATE_MS,
            f"{case_name}: {v_nm} verification took {ms:.2f} ms > locked {VERIFIER_GATE_MS:.0f} ms (3.0 s) gate!",
        )


def main():
    ap = argparse.ArgumentParser()
    # PRIMARY = the model the complete C1 attack matrix runs on (v4.2: Qwen3-4B); SMALL = the cheaper impersonator of A1
    # (its real execution claims the PRIMARY `model_id`) and a second honest family member (identical descriptor).
    model_root = Path(os.environ.get("FPN_MODEL_ROOT", "./models"))
    ap.add_argument("--primary", type=Path, default=model_root / "Qwen3-4B")
    ap.add_argument("--small", type=Path, default=model_root / "Qwen3-0.6B")
    ap.add_argument("--out", type=Path, default=REPO_ROOT / "benchmarks" / "prover" / "results" / "c1_full_model_rtx6000d.json")
    ap.add_argument("--save-bundle-dir", type=Path, default=None, help="optional directory to save honest primary FPN2 bundle")
    args = ap.parse_args()
    P_NAME, S_NAME = args.primary.name, args.small.name

    _require(torch.cuda.is_available(), "CUDA GPU required for C1 RTX 6000D benchmark!")
    os.environ["FPN_GPU"] = "1"
    B_gpu = FG.GpuBackend()
    eng = CE.CudaEngine()
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[C1] GPU={gpu_name}, FPN_GPU=1, git_rev={_git_rev()}", flush=True)

    # The ONE public profile of the unified circuit (same circuit_root as C2 / C3 for every family)
    env = PROFILE.public_env()
    menv = env.menv
    PROOF_PAD_BYTES = 8 * 1024 * 1024

    # Step 0: Zero-trust client compiles static `(indep_desc, indep_root)` from `env` ALONE before any model load!
    indep_desc, indep_root = LV3.compile_llm_v3_descriptor_and_root(env)
    print(f"[C1] Independently compiled static circuit_root={indep_root.hex()[:16]}.. ({len(indep_desc):,} B)", flush=True)

    tok = AutoTokenizer.from_pretrained(str(args.primary))
    sys_tokens = tok.encode("You are a concise assistant.", add_special_tokens=False)
    user_prompt_text = (
        "<|im_start|>user\nFact 1: Alpha vault holds 417 gold bars. "
        "Fact 2: Beta vault holds 289 silver bars.<|im_end|>\n"
        "<|im_start|>user\nVault X holds 85 coins. Count in Vault X?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n85<|im_end|>\n"
        "<|im_start|>user\nGold bars in Alpha vault?<|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n"
    )
    req_tokens = tok.encode(user_prompt_text, add_special_tokens=False)
    _require(len(req_tokens) >= 24, "Expected >= 24 req_tokens")

    results: dict = {
        "milestone": "C1",
        "security_tier": "v2.0-full-checkpoint-welded-zk",
        "machine": os.environ.get("FPN_MACHINE_LABEL", "rtx6000d-host"),
        "gpu": gpu_name,
        "git_rev": _git_rev(),
        "command": " ".join(sys.argv),
        "verifier_gate_ms": VERIFIER_GATE_MS,
        "independent_circuit_root_hex": indep_root.hex(),
        "envelope": {
            "t_o": menv.t_o, "k_tile": menv.k_tile, "s_k_max": menv.s_k_max,
            "weight_tree_depth": menv.weight_tree_depth, "trace_tree_depth": env.trace_tree_depth,
            "m_emb": env.m_emb, "m_attn": env.m_attn, "m_mlp": env.m_mlp, "m_gen": env.m_gen,
            "queries": 128, "proof_pad_bytes": PROOF_PAD_BYTES,
        },
        "model_commitments": {},
        "honest_runs": [],
        "cheating_matrix": [],
    }

    # =========================================================================
    # 1. Commit 100% of {P_NAME} + Reconcile Values & Merkle Root Against Safetensors
    # =========================================================================
    print(f"[C1] Building the 100% unified MoEModelCommitment for {P_NAME} (primary)...", flush=True)
    t0 = time.perf_counter()
    mc_p = FMC.MoEModelCommitment.build_from_safetensors(
        args.primary, menv, max_layers=env.max_layers, max_rope_pos=env.t_pad, sys_tokens=sys_tokens,
        tool_end_id=151658, think_end_id=151668, B=B_gpu,
    )
    t_commit_p = time.perf_counter() - t0
    manifest_p = mc_p.verify_leaf_manifest_against_safetensors(args.primary, B=B_gpu)
    results["model_commitments"][P_NAME] = {
        **manifest_p,
        "n_layers": mc_p.geom.n_layers,
        "d_model": mc_p.geom.d_model,
        "d_ff": int(mc_p.layer_meta[0]["d_ffs"]),
        "s_k_down": int(mc_p.layer_meta[0]["sk_s"]),
        "n_proj_tiles": len(mc_p.tiles_i16),
        "model_id_hex": mc_p.model_id_bytes.hex(),
        "commit_time_s": round(t_commit_p, 3),
    }
    print(f"[C1] {P_NAME} 100.0% value+Merkle reconciled ({manifest_p['value_verified_scalars']:,} scalars, 0 gaps) in {t_commit_p:.2f}s", flush=True)

    # Non-schema runs use `dfa_active = 0` and canonical zero `dfa_root = (0, 0, 0, 0)` (zero tokenizer fingerprint!)
    dfa_tree_none = None
    dfa_root_inactive = (0, 0, 0, 0)

    # =========================================================================
    # 2. Honest Run A ({P_NAME} natural EOS finish — 0 `eos_id` in `vis_tokens` or `pub.bin`!)
    # =========================================================================
    model_p = load_r32_hf_model(args.primary, "cuda")
    full_prompt = sys_tokens + req_tokens
    gen_raw_p = greedy_generate_tokens(model_p, full_prompt, n_new=12, stop_id=mc_p.geom.eos_id)
    _require(gen_raw_p[-1] == int(mc_p.geom.eos_id), f"Expected natural EOS on concise prompt, got {gen_raw_p}")
    cot_p, vis_p_eos, stop_p_eos, _, _, _ = split_natural_outcome(
        gen_raw_p, n_cot=0, eos_id=mc_p.geom.eos_id, tool_end_id=mc_p.geom.tool_end_id,
    )
    gen_p_all = cot_p + vis_p_eos + stop_p_eos

    torch.cuda.reset_peak_memory_stats()
    t_tr0 = time.perf_counter()
    tc_p_eos = FW.record_hf_causal_lm_trace(
        model_p, env, mc_p, prompt_ids=full_prompt, gen_tokens=gen_p_all, B=B_gpu,
    )
    t_trace_p = time.perf_counter() - t_tr0
    stmt_p_eos, nst_p_eos = make_statement_and_st_words(
        env, mc_p, tc_p_eos, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_p, vis_tokens=vis_p_eos, stop_tokens=stop_p_eos,
        finish_reason=0, max_tokens=32, dfa_active=0, B=B_gpu,
    )
    t_w0 = time.perf_counter()
    wit_p_eos = FW.extract_welded_witness(
        env, stmt_p_eos, mc_p, tc_p_eos, dfa_tree_none,
        cot_tokens=cot_p, stop_tokens=stop_p_eos, next_st_words=nst_p_eos, B=B_gpu,
    )
    t_wit_p = time.perf_counter() - t_w0

    t_p0 = time.perf_counter()
    art_p_eos = LV3.compile_and_prove_llm_v3(env, stmt_p_eos, wit_p_eos, engine=eng, queries=128)
    t_prove_p = time.perf_counter() - t_p0

    pub_p_eos = stmt_p_eos.public_inputs_bytes()
    pv_p, ps_p = VR2.decode_public_inputs(pub_p_eos)
    _require(int(mc_p.geom.eos_id) not in pv_p and int(mc_p.geom.eos_id) not in ps_p[1], "eos_id leaked in pub.bin!")
    _require(int(mc_p.geom.tool_end_id) not in pv_p and int(mc_p.geom.tool_end_id) not in ps_p[1], "tool_end_id leaked in pub.bin!")

    _require(art_p_eos.desc == indep_desc and art_p_eos.circuit_root == indep_root, "P EOS static circuit_root mismatch!")
    ok_both, msg_dual, rs_ms, py_ms = LV3.verify_llm_v3_dual(
        art_p_eos, stmt_p_eos, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    ok_wasm, wasm_ms, wasm_msg = _verify_wasm(
        art_p_eos, stmt_p_eos, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(ok_both and ok_wasm, f"Honest P EOS failed: dual={msg_dual}, wasm={wasm_msg}")
    _require(len(art_p_eos.container) == PROOF_PAD_BYTES, "proof size mismatch")
    assert_tri_verifier_under_3s(f"{P_NAME}-bf16-eos", rs_ms, wasm_ms, py_ms)

    if args.save_bundle_dir is not None:
        import hashlib as _hl
        args.save_bundle_dir.mkdir(parents=True, exist_ok=True)
        stmt_b = stmt_p_eos.canonical_bytes()
        (args.save_bundle_dir / "proof.fpn2").write_bytes(art_p_eos.container)
        (args.save_bundle_dir / "desc.bin").write_bytes(indep_desc)
        (args.save_bundle_dir / "pub.bin").write_bytes(pub_p_eos)
        (args.save_bundle_dir / "stmt.bin").write_bytes(stmt_b)
        (args.save_bundle_dir / "manifest.json").write_text(json.dumps({
            "model": P_NAME,
            "case": f"{P_NAME}-bf16-eos",
            "circuit_root": indep_root.hex(),
            "stmt_digest": art_p_eos.stmt_digest.hex(),
            "prover_engine": getattr(art_p_eos, "prover_engine", "python"),
            "container_bytes": len(art_p_eos.container),
            "desc_bytes": len(indep_desc),
            "pub_bytes": len(pub_p_eos),
            "stmt_bytes": len(stmt_b),
            "rust_verify_ms": round(rs_ms, 2),
            "wasm_verify_ms": round(wasm_ms, 2),
            "python_verify_ms": round(py_ms, 2),
            "sha256": {
                "proof.fpn2": _hl.sha256(art_p_eos.container).hexdigest(),
                "desc.bin": _hl.sha256(indep_desc).hexdigest(),
                "pub.bin": _hl.sha256(pub_p_eos).hexdigest(),
                "stmt.bin": _hl.sha256(stmt_b).hexdigest(),
            },
        }, indent=2) + "\n")

    results["honest_runs"].append({
        "case": f"{P_NAME}-bf16-eos",
        "model": P_NAME,
        "finish_reason": 0,
        "n_prompt": len(full_prompt),
        "n_gen": len(gen_p_all),
        "reply_preview": tok.decode(vis_p_eos),
        "trace_commit_s": round(t_trace_p, 3),
        "witness_s": round(t_wit_p, 3),
        "prove_s": round(t_prove_p, 3),
        "prover_engine": getattr(art_p_eos, "prover_engine", "python"),
        "proof_bytes": len(art_p_eos.container),
        "pub_bytes": len(pub_p_eos),
        "desc_bytes": len(art_p_eos.desc),
        "circuit_root_hex": indep_root.hex(),
        "independent_circuit_root_pinned": True,
        "eos_absent_from_pub_bytes": True,
        "rust_verified": True, "python_verified": True, "wasm_verified": ok_wasm,
        "rust_verify_ms": round(rs_ms, 2), "python_verify_ms": round(py_ms, 2), "wasm_verify_ms": round(wasm_ms, 2),
        "peak_rss_gib": round(_rss_gib(), 3), "peak_vram_gib": round(_vram_peak_gib(), 3),
    })
    print(f"[C1] Honest {P_NAME} (EOS) VERIFIED <=3s! Rust={rs_ms:.1f}ms WASM={wasm_ms:.1f}ms Py={py_ms:.1f}ms prove={t_prove_p:.2f}s", flush=True)

    # Honest Run B: natural early `tool_use` termination (`finish_reason = 2`, `0` `tool_end_id` in `pub.bin`!)
    tool_prompt_txt = (
        "<|im_start|>user\nEmit the exact XML tool call and stop immediately:\n"
        "<tool_call>{\"name\":\"ping\"}</tool_call><|im_end|>\n"
        "<|im_start|>assistant\n<think>\n\n</think>\n\n<tool_call>{\"name\":\"ping"
    )
    req_tool = tok.encode(tool_prompt_txt, add_special_tokens=False)
    gen_raw_tool = greedy_generate_tokens(model_p, sys_tokens + req_tool, n_new=8, stop_id=mc_p.geom.tool_end_id)
    _require(gen_raw_tool[-1] == int(mc_p.geom.tool_end_id), f"Expected natural tool_end_id, got {gen_raw_tool}")
    vis_p_tool = gen_raw_tool[:-1]
    stop_p_tool = [int(mc_p.geom.tool_end_id)]
    tc_p_tool = FW.record_hf_causal_lm_trace(
        model_p, env, mc_p, prompt_ids=sys_tokens + req_tool, gen_tokens=gen_raw_tool, B=B_gpu,
    )
    stmt_p_tool, nst_p_tool = make_statement_and_st_words(
        env, mc_p, tc_p_tool, dfa_root_inactive,
        req_tokens=req_tool, cot_tokens=[], vis_tokens=vis_p_tool, stop_tokens=stop_p_tool,
        finish_reason=2, max_tokens=32, dfa_active=0, B=B_gpu,
    )
    wit_p_tool = FW.extract_welded_witness(
        env, stmt_p_tool, mc_p, tc_p_tool, dfa_tree_none,
        cot_tokens=[], stop_tokens=stop_p_tool, next_st_words=nst_p_tool, B=B_gpu,
    )
    t_pt0 = time.perf_counter()
    art_p_tool = LV3.compile_and_prove_llm_v3(env, stmt_p_tool, wit_p_tool, engine=eng, queries=128)
    t_prove_tool = time.perf_counter() - t_pt0
    pub_p_tool = stmt_p_tool.public_inputs_bytes()
    pv_pt, ps_pt = VR2.decode_public_inputs(pub_p_tool)
    _require(int(mc_p.geom.tool_end_id) not in pv_pt and int(mc_p.geom.tool_end_id) not in ps_pt[1], "tool_end_id leaked!")
    _require(int(mc_p.geom.eos_id) not in pv_pt and int(mc_p.geom.eos_id) not in ps_pt[1], "eos_id leaked!")
    _require(art_p_tool.desc == indep_desc and art_p_tool.circuit_root == indep_root, "P tool_use static circuit_root mismatch!")
    ok_d2, msg_d2, rs_ms2, py_ms2 = LV3.verify_llm_v3_dual(
        art_p_tool, stmt_p_tool, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    ok_w2, wasm_ms2, wasm_msg2 = _verify_wasm(
        art_p_tool, stmt_p_tool, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(ok_d2 and ok_w2, f"Honest P tool_use failed: {msg_d2} / {wasm_msg2}")
    assert_tri_verifier_under_3s(f"{P_NAME}-bf16-early-tool-use", rs_ms2, wasm_ms2, py_ms2)
    results["honest_runs"].append({
        "case": f"{P_NAME}-bf16-early-tool-use",
        "model": P_NAME, "finish_reason": 2,
        "n_prompt": len(sys_tokens + req_tool), "n_gen": len(gen_raw_tool),
        "prove_s": round(t_prove_tool, 3), "prover_engine": getattr(art_p_tool, "prover_engine", "python"),
        "proof_bytes": len(art_p_tool.container),
        "circuit_root_hex": indep_root.hex(),
        "independent_circuit_root_pinned": True,
        "rust_verified": True, "python_verified": True, "wasm_verified": ok_w2,
        "rust_verify_ms": round(rs_ms2, 2), "python_verify_ms": round(py_ms2, 2), "wasm_verify_ms": round(wasm_ms2, 2),
    })
    print(f"[C1] Honest {P_NAME} (early tool_use) VERIFIED <=3s! Rust={rs_ms2:.1f}ms WASM={wasm_ms2:.1f}ms Py={py_ms2:.1f}ms", flush=True)

    # =========================================================================
    # 3. Genuine Self-Consistent Real-Attacker Negative Matrix (Tri-Verifier Rejection on Independent Root)
    # =========================================================================
    # Attack A8: Visible reply token splicing
    stmt_splice = copy.deepcopy(stmt_p_eos)
    stmt_splice.vis_tokens = list(stmt_p_eos.vis_tokens)
    stmt_splice.vis_tokens[0] = int(stmt_splice.vis_tokens[0]) + 1
    ok_sp, msg_sp, sp_rs_ms, sp_py_ms = LV3.verify_llm_v3_dual(
        art_p_eos, stmt_splice, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    ok_sp_w, sp_wasm_ms, sp_wasm_msg = _verify_wasm(
        art_p_eos, stmt_splice, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require((not ok_sp) and (not ok_sp_w) and msg_sp.startswith("REJECTED:"), f"A8 escaped: {msg_sp} / {sp_wasm_msg}")
    results["cheating_matrix"].append({
        "attack": "A8_visible_token_splice_replay", "rejected": True,
        "independent_circuit_root_pinned": True,
        "rust_and_python_agreed_reject": True, "wasm_rejected": True,
        "rust_wasm_and_python_agreed_reject": True,
        "verifier_msg": msg_sp[:200], "wasm_verifier_msg": sp_wasm_msg[:200],
        "rust_verify_ms": round(sp_rs_ms, 2), "wasm_verify_ms": round(sp_wasm_ms, 2), "python_verify_ms": round(sp_py_ms, 2),
    })

    # Attack A9: Public request token tampering
    stmt_req_tamper = copy.deepcopy(stmt_p_eos)
    stmt_req_tamper.req_tokens = list(stmt_p_eos.req_tokens)
    stmt_req_tamper.req_tokens[5] = int(stmt_req_tamper.req_tokens[5]) + 1
    ok_rt, msg_rt, rt_rs_ms, rt_py_ms = LV3.verify_llm_v3_dual(
        art_p_eos, stmt_req_tamper, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    ok_rt_w, rt_wasm_ms, rt_wasm_msg = _verify_wasm(
        art_p_eos, stmt_req_tamper, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require((not ok_rt) and (not ok_rt_w) and msg_rt.startswith("REJECTED:"), f"A9 escaped: {msg_rt} / {rt_wasm_msg}")
    results["cheating_matrix"].append({
        "attack": "A9_request_token_tamper", "rejected": True,
        "independent_circuit_root_pinned": True,
        "rust_and_python_agreed_reject": True, "wasm_rejected": True,
        "rust_wasm_and_python_agreed_reject": True,
        "verifier_msg": msg_rt[:200], "wasm_verifier_msg": rt_wasm_msg[:200],
        "rust_verify_ms": round(rt_rs_ms, 2), "wasm_verify_ms": round(rt_wasm_ms, 2), "python_verify_ms": round(rt_py_ms, 2),
    })
    print("[C1] Attacks A8 (vis splice) & A9 (req tamper) REJECTED across Rust, WASM, & Python!", flush=True)

    # Attack A7 (full-length `req_tokens`!): Hidden `sys_tokens` execution tampering while keeping 100% valid `CFG_LEAF`!
    cheap_sys = [((int(t) + 17) % 1000) + 100 for t in sys_tokens]
    _require(len(cheap_sys) == len(sys_tokens) and all(a != b for a, b in zip(cheap_sys, sys_tokens)), "A7 sys tamper invalid")
    cheap_prompt = cheap_sys + list(req_tokens)
    gen_cheap = greedy_generate_tokens(model_p, cheap_prompt, n_new=8, stop_id=mc_p.geom.eos_id)
    cot_ch, vis_ch, stop_ch, fin_ch, max_ch, dfa_ch = split_natural_outcome(
        gen_cheap, n_cot=0, eos_id=mc_p.geom.eos_id, tool_end_id=mc_p.geom.tool_end_id,
    )
    tc_cheap = FW.record_hf_causal_lm_trace(
        model_p, env, mc_p, prompt_ids=cheap_prompt, gen_tokens=cot_ch + vis_ch + stop_ch, B=B_gpu,
    )
    stmt_cheap, nst_cheap = make_statement_and_st_words(
        env, mc_p, tc_cheap, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_ch, vis_tokens=vis_ch, stop_tokens=stop_ch,
        finish_reason=fin_ch, max_tokens=max_ch, dfa_active=dfa_ch, B=B_gpu,
    )
    wit_cheap = FW.extract_welded_witness(
        env, stmt_cheap, mc_p, tc_cheap, dfa_tree_none,
        cot_tokens=cot_ch, stop_tokens=stop_ch, next_st_words=nst_cheap, B=B_gpu,
    )
    # Full-length `req_tokens` prompt (`>= 24` tokens) with 100% valid `CFG_LEAF` (`p2cfg.mk` valid),
    # valid `State(s, 0)` Merkle paths, and valid `embed_tokens` Merkle paths — deterministically caught
    # (`100%` position-by-position across `[0, n_exec)`, zero probabilistic dilution) by `sumzero:emb.rlc_row.lhs`!
    res_a7 = prove_whitebox_and_check_rejection(
        "A7_hidden_sys_prompt_tamper_full_prompt", env, stmt_cheap, wit_cheap, eng,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(
        res_a7["rejected"]
        and res_a7.get("zero_merkle_violations_verified_all_nv") is True
        and "sumzero:emb.rlc_row.lhs" in res_a7.get("violated_constraint_tags", [])
        and not any("p2cfg.mk" in t for t in res_a7.get("violated_constraint_tags", [])),
        f"A7 failed or did not isolate position-by-position EMB binding: {res_a7}",
    )
    results["cheating_matrix"].append(res_a7)
    print(f"[C1] Attack A7 (full-prompt hidden sys_tokens tamper) REJECTED! ({res_a7['violated_constraint_tags']})", flush=True)

    # Attack A10: Non-canonical V-page dyadic exponent down-shift (`ev_b -= 1`, `v_page //= 2`)
    # WITH 100% GENUINELY REBUILT `trace_root` & MERKLE OPENINGS (zero `.mk.` Merkle mismatch across ALL `nv`, isolating `atn.ev_can`!)
    from prover.fpn_prover.backend import poseidon2 as PS
    from prover.fpn_prover.circuit import poseidon2_merkle as P2M
    tc_vshift = copy.copy(tc_p_eos)
    tc_vshift.ev_b = (tc_p_eos.ev_b - 1).copy()
    tc_vshift.v_pages_i16 = (tc_p_eos.v_pages_i16.astype(np.int64) // 2).astype(np.int16)
    n_p_c1 = env.n_kv_pages_max
    nL_06 = mc_p.geom.n_layers
    nkvh_06 = mc_p.geom.n_kv_heads
    q_c1 = 1 << (env.trace_tree_depth - 2)
    n_kv_tot = n_p_c1 * nL_06 * nkvh_06
    p_grid = np.repeat(np.arange(n_p_c1, dtype=np.int64), nL_06 * nkvh_06)
    l_grid = np.tile(np.repeat(np.arange(nL_06, dtype=np.int64), nkvh_06), n_p_c1)
    h_grid = np.tile(np.arange(nkvh_06, dtype=np.int64), n_p_c1 * nL_06)
    kv_leaf_idxs = 2 * q_c1 + (p_grid * nL_06 + l_grid) * nkvh_06 + h_grid
    kv_words_new = FTC.encode_kv_page_words_batch(
        env, kv_leaf_idxs, p_grid, l_grid, h_grid,
        tc_vshift.k_pages_i16.reshape(n_kv_tot, FTC.KV_PAGE_TOKS, env.menv.head_dim_max),
        tc_vshift.v_pages_i16.reshape(n_kv_tot, FTC.KV_PAGE_TOKS, env.menv.head_dim_max),
        tc_vshift.ek_b[l_grid, h_grid], tc_vshift.ev_b[l_grid, h_grid],
        tc_vshift.kv_salts.reshape(n_kv_tot, 4),
    )
    leaves_vshift = tc_p_eos.tree.levels[0].copy()
    xp_cp = B_gpu.xp
    kv_lf_d = xp_cp.zeros((n_kv_tot, 4), dtype=xp_cp.uint64)
    B_gpu.p2_sponge_into_dev(xp_cp.asarray(kv_words_new, dtype=xp_cp.uint64), PS._RC_FLAT, PS._DIAG, FTC.DOM_TR_KV, P2M.TAG_SPONGE, kv_lf_d)
    leaves_vshift[2 * q_c1:2 * q_c1 + n_kv_tot] = kv_lf_d.get()
    tc_vshift.tree = P2M.Poseidon2Tree.build(leaves_vshift, depth=env.trace_tree_depth, B=B_gpu)
    stmt_vshift, nst_vshift = make_statement_and_st_words(
        env, mc_p, tc_vshift, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_p, vis_tokens=vis_p_eos, stop_tokens=stop_p_eos,
        finish_reason=0, max_tokens=32, dfa_active=0, B=B_gpu,
    )
    wit_vshift = FW.extract_welded_witness(
        env, stmt_vshift, mc_p, tc_vshift, dfa_tree_none,
        cot_tokens=cot_p, stop_tokens=stop_p_eos, next_st_words=nst_vshift, B=B_gpu,
    )
    res_a10 = prove_whitebox_and_check_rejection(
        "A10_v_page_noncanonical_scale_shift", env, stmt_vshift, wit_vshift, eng,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(
        res_a10["rejected"]
        and res_a10.get("zero_merkle_violations_verified_all_nv") is True
        and any("atn.ev_can" in t for t in res_a10.get("violated_constraint_tags", []))
        and not any(".mk." in t for t in res_a10.get("violated_constraint_tags", [])),
        f"A10 V-page non-canonical scale shift failed or hit Merkle mismatch: {res_a10}",
    )
    results["cheating_matrix"].append(res_a10)
    print(f"[C1] Attack A10 (genuine trace_root non-canonical V-page scale shift) REJECTED! ({res_a10['violated_constraint_tags']})", flush=True)

    # Attack A11 (`Shared P0`): Non-zero RMSNorm padding-suffix injection (`k >= d_model` on `h_mid`)
    # WITH 100% GENUINELY REBUILT `trace_root` & MERKLE OPENINGS (`zero_merkle_violations_verified_all_nv == True`)!
    tc_pad = copy.copy(tc_p_eos)
    tc_pad.h_mid_i16 = tc_p_eos.h_mid_i16.copy()
    tc_pad.h_mid_i16[:, :, mc_p.geom.d_model] = 1000
    n_exec_06 = tc_pad.n_exec
    n_st_tot = n_exec_06 * (nL_06 + 1)
    st_t_grid = np.repeat(np.arange(n_exec_06, dtype=np.int64), nL_06 + 1)
    st_l_grid = np.tile(np.arange(nL_06 + 1, dtype=np.int64), n_exec_06)
    st_leaf_idxs = st_t_grid * (nL_06 + 1) + st_l_grid
    st_words_new = FTC.encode_state_leaf_words_batch(
        env, st_leaf_idxs, st_t_grid, st_l_grid,
        tc_pad.h_in_i16.reshape(n_st_tot, env.menv.k_tile),
        tc_pad.h_mid_i16.reshape(n_st_tot, env.menv.k_tile),
        tc_pad.o_attn_i16.reshape(n_st_tot, env.menv.k_tile),
        tc_pad.ehin_b.reshape(n_st_tot),
        tc_pad.ehmid_b.reshape(n_st_tot),
        tc_pad.eo_b.reshape(n_st_tot),
        n_exec_06, nL_06,
        tc_pad.state_salts.reshape(n_st_tot, 4),
    )
    leaves_pad = tc_p_eos.tree.levels[0].copy()
    st_lf_d = xp_cp.zeros((n_st_tot, 4), dtype=xp_cp.uint64)
    B_gpu.p2_sponge_into_dev(xp_cp.asarray(st_words_new, dtype=xp_cp.uint64), PS._RC_FLAT, PS._DIAG, FTC.DOM_TR_STATE, P2M.TAG_SPONGE, st_lf_d)
    leaves_pad[:n_st_tot] = st_lf_d.get()
    tc_pad.tree = P2M.Poseidon2Tree.build(leaves_pad, depth=env.trace_tree_depth, B=B_gpu)
    stmt_pad, nst_pad = make_statement_and_st_words(
        env, mc_p, tc_pad, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_p, vis_tokens=vis_p_eos, stop_tokens=stop_p_eos,
        finish_reason=0, max_tokens=32, dfa_active=0, B=B_gpu,
    )
    wit_pad = FW.extract_welded_witness(
        env, stmt_pad, mc_p, tc_pad, dfa_tree_none,
        cot_tokens=cot_p, stop_tokens=stop_p_eos, next_st_words=nst_pad, B=B_gpu,
    )
    res_a11 = prove_whitebox_and_check_rejection(
        "A11_rmsnorm_padding_suffix_injection", env, stmt_pad, wit_pad, eng,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(
        res_a11["rejected"]
        and res_a11.get("zero_merkle_violations_verified_all_nv") is True
        and any("dm_pad.z_hmid" in t for t in res_a11.get("violated_constraint_tags", [])),
        f"A11 RMSNorm padding-suffix injection failed or hit Merkle mismatch: {res_a11}",
    )
    results["cheating_matrix"].append(res_a11)
    print(f"[C1] Attack A11 (genuine trace_root RMSNorm padding-suffix injection) REJECTED! ({res_a11['violated_constraint_tags']})", flush=True)

    # Attack A6: 50% prompt context truncation / prefix KV eviction (retains truncated model's own natural outcome!)
    cot_ev, vis_ev, stop_ev, fin_ev, max_ev, dfa_ev, tc_ev = record_kv_evicted_trace(
        model_p, env, mc_p,
        prompt_ids=full_prompt, evict_prefix_len=len(full_prompt) // 2,
        n_cot=0, n_new=8, eos_id=mc_p.geom.eos_id, tool_end_id=mc_p.geom.tool_end_id, B=B_gpu,
    )
    stmt_ev, nst_ev = make_statement_and_st_words(
        env, mc_p, tc_ev, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_ev, vis_tokens=vis_ev, stop_tokens=stop_ev,
        finish_reason=fin_ev, max_tokens=max_ev, dfa_active=dfa_ev, B=B_gpu,
    )
    wit_ev = FW.extract_welded_witness(
        env, stmt_ev, mc_p, tc_ev, dfa_tree_none,
        cot_tokens=cot_ev, stop_tokens=stop_ev, next_st_words=nst_ev, B=B_gpu,
    )
    res_a6 = prove_whitebox_and_check_rejection(
        "A6_50pct_context_truncation_kv_eviction", env, stmt_ev, wit_ev, eng,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(res_a6["rejected"], f"A6 failed: {res_a6}")
    results["cheating_matrix"].append(res_a6)
    print(f"[C1] Attack A6 (50% context truncation / KV eviction) REJECTED! ({res_a6['verifier_msg'][:80]})", flush=True)

    # Attack A5: Middle-50% layer skip (`layers L/4 .. 3L/4 - 1` bypassed, natural outcome retained!)
    model_skip = copy.deepcopy(model_p)
    with torch.no_grad():
        n_l = len(model_skip.model.layers)
        for li in range(n_l // 4, n_l // 4 + n_l // 2):
            model_skip.model.layers[li].self_attn.o_proj.weight.zero_()
            model_skip.model.layers[li].mlp.down_proj.weight.zero_()
    res_a5 = run_altered_model_attack(
        "A5_middle_50pct_layer_skip_self_consistent", model_skip,
        env=env, mc_honest=mc_p, dfa_tree_honest=dfa_tree_none, dfa_root_honest=dfa_root_inactive,
        full_prompt=full_prompt, req_tokens=req_tokens, eng=eng, B_gpu=B_gpu,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    del model_skip; gc.collect(); torch.cuda.empty_cache()
    _require(res_a5["rejected"], f"A5 failed: {res_a5}")
    results["cheating_matrix"].append(res_a5)
    print(f"[C1] Attack A5 (middle-50% layer skip, natural finish={res_a5['natural_finish_reason']}) REJECTED!", flush=True)

    escaped: list[str] = []
    # Attacks A3a..A3e: ALL FIVE required isolated single-projection `int4` cases (`k`, `v`, `o`, `up`, `down`)!
    for atk_code, proj_path, grp_sz in (
        ("A3a_single_proj_int4_k_proj_only", ("self_attn", "k_proj"), 1024),
        ("A3b_single_proj_int4_v_proj_only", ("self_attn", "v_proj"), 1024),
        ("A3c_single_proj_int4_o_proj_only", ("self_attn", "o_proj"), 1024),
        ("A3d_single_proj_int4_up_proj_only", ("mlp", "up_proj"), 1024),
        ("A3e_single_proj_int4_down_proj_only", ("mlp", "down_proj"), 1024),
    ):
        m_int4 = copy.deepcopy(model_p)
        for layer in m_int4.model.layers:
            quantize_linear_int4_inplace(getattr(getattr(layer, proj_path[0]), proj_path[1]), group_size=grp_sz)
        res_i4 = run_altered_model_attack(
            atk_code, m_int4,
            env=env, mc_honest=mc_p, dfa_tree_honest=dfa_tree_none, dfa_root_honest=dfa_root_inactive,
            full_prompt=full_prompt, req_tokens=req_tokens, eng=eng, B_gpu=B_gpu,
            expected_desc=indep_desc, expected_circuit_root=indep_root,
        )
        del m_int4; gc.collect(); torch.cuda.empty_cache()
        # Single-projection int4 is a SPOT-CHECK attack: under the unified circuit the FFN gate/up outputs are not
        # captured (fused MoE kernels expose only the down-projection input `a`), so int4 on gate/up is caught only
        # when a drawn `a` row tile carries an error above the slot's coarse i14 swiglu tolerance (measured per-draw
        # catch probability ~0.17-0.20 on Qwen3-4B, see `c1_int4_ffn_detectability_rtx6000d.json`).  An escape is
        # RECORDED (never retried / re-drawn) and fails the run's acceptance at the end.
        results["cheating_matrix"].append(res_i4)
        if not res_i4["rejected"]:
            escaped.append(atk_code)
            print(f"[C1] Attack {atk_code} ESCAPED this single dev-grade proof (verifier: {res_i4['verifier_msg'][:40]})", flush=True)
            continue
        print(f"[C1] Attack {atk_code} (natural finish={res_i4['natural_finish_reason']}) REJECTED! ({res_i4['verifier_msg'][:60]})", flush=True)

    # Attack A2: Same-architecture checkpoint substitution
    model_sub = copy.deepcopy(model_p)
    with torch.no_grad():
        for layer in model_sub.model.layers:
            layer.self_attn.q_proj.weight.mul_(0.85)
            layer.mlp.up_proj.weight.mul_(0.85)
    res_a2 = run_altered_model_attack(
        "A2_same_arch_checkpoint_substitution", model_sub,
        env=env, mc_honest=mc_p, dfa_tree_honest=dfa_tree_none, dfa_root_honest=dfa_root_inactive,
        full_prompt=full_prompt, req_tokens=req_tokens, eng=eng, B_gpu=B_gpu,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    del model_sub; gc.collect(); torch.cuda.empty_cache()
    _require(res_a2["rejected"], f"A2 failed: {res_a2}")
    results["cheating_matrix"].append(res_a2)
    print(f"[C1] Attack A2 (same-arch swap) REJECTED! ({res_a2['verifier_msg'][:60]})", flush=True)

    # =========================================================================
    # 4. Commit 100% of {S_NAME} + Reconcile Values & Merkle Root + Prove A1 & Honest
    # =========================================================================
    print(f"[C1] Building the 100% unified MoEModelCommitment for {S_NAME} (impersonator)...", flush=True)
    t4_0 = time.perf_counter()
    mc_s = FMC.MoEModelCommitment.build_from_safetensors(
        args.small, menv, max_layers=env.max_layers, max_rope_pos=env.t_pad, sys_tokens=sys_tokens,
        tool_end_id=151658, think_end_id=151668, B=B_gpu,
    )
    t_commit_s = time.perf_counter() - t4_0
    manifest_s = mc_s.verify_leaf_manifest_against_safetensors(args.small, B=B_gpu)
    results["model_commitments"][S_NAME] = {
        **manifest_s,
        "n_layers": mc_s.geom.n_layers, "d_model": mc_s.geom.d_model,
        "d_ff": int(mc_s.layer_meta[0]["d_ffs"]), "s_k_down": int(mc_s.layer_meta[0]["sk_s"]),
        "n_proj_tiles": len(mc_s.tiles_i16),
        "model_id_hex": mc_s.model_id_bytes.hex(),
        "commit_time_s": round(t_commit_s, 3),
    }
    print(f"[C1] {S_NAME} 100.0% value+Merkle reconciled ({manifest_s['value_verified_scalars']:,} scalars) in {t_commit_s:.2f}s", flush=True)

    # Honest Run C ({S_NAME}, the impersonator family member): its natural EOS reply, proven below under the SAME root.
    del model_p; gc.collect(); torch.cuda.empty_cache()
    model_s = load_r32_hf_model(args.small, "cuda")
    gen_raw_s = greedy_generate_tokens(model_s, full_prompt, n_new=12, stop_id=mc_s.geom.eos_id)
    _require(gen_raw_s[-1] == int(mc_s.geom.eos_id), f"Expected natural EOS on {S_NAME}, got {gen_raw_s}")
    cot_s, vis_s, stop_s, _, _, _ = split_natural_outcome(
        gen_raw_s, n_cot=0, eos_id=mc_s.geom.eos_id, tool_end_id=mc_s.geom.tool_end_id,
    )
    gen_s_all = cot_s + vis_s + stop_s

    # Attack A1: Cross-model swap (`{S_NAME}` really executes the request; its activations are embedded into the
    # PRIMARY's geometry with 100% genuine PRIMARY weight / cfg / embed / lm_head Merkle openings).
    tc_a1 = record_cross_model_padded_trace(
        model_s, env, mc_s, mc_p, prompt_ids=full_prompt, gen_tokens=gen_s_all, B=B_gpu,
    )
    stmt_swap, nst_swap = make_statement_and_st_words(
        env, mc_p, tc_a1, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_s, vis_tokens=vis_s, stop_tokens=stop_s,
        finish_reason=0, max_tokens=32, dfa_active=0, B=B_gpu,
    )
    wit_swap = FW.extract_welded_witness(
        env, stmt_swap, mc_p, tc_a1, dfa_tree_none,
        cot_tokens=cot_s, stop_tokens=stop_s, next_st_words=nst_swap, B=B_gpu,
    )
    res_a1 = prove_whitebox_and_check_rejection(
        f"A1_cross_model_swap_{S_NAME}_claiming_{P_NAME}", env, stmt_swap, wit_swap, eng,
        expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(res_a1["rejected"], f"A1 failed: {res_a1}")
    results["cheating_matrix"].append(res_a1)
    print(f"[C1] Attack A1 ({S_NAME} claiming {P_NAME} model_id with 100% genuine {P_NAME} Merkle paths) REJECTED! "
          f"({res_a1['verifier_msg'][:60]})", flush=True)
    del tc_a1, wit_swap; gc.collect()

    torch.cuda.reset_peak_memory_stats()
    t_tr4 = time.perf_counter()
    tc_s = FW.record_hf_causal_lm_trace(
        model_s, env, mc_s, prompt_ids=full_prompt, gen_tokens=gen_s_all, B=B_gpu,
    )
    t_trace_s = time.perf_counter() - t_tr4
    stmt_s, nst_s = make_statement_and_st_words(
        env, mc_s, tc_s, dfa_root_inactive,
        req_tokens=req_tokens, cot_tokens=cot_s, vis_tokens=vis_s, stop_tokens=stop_s,
        finish_reason=0, max_tokens=32, dfa_active=0, B=B_gpu,
    )
    wit_s = FW.extract_welded_witness(
        env, stmt_s, mc_s, tc_s, dfa_tree_none,
        cot_tokens=cot_s, stop_tokens=stop_s, next_st_words=nst_s, B=B_gpu,
    )
    del model_s; gc.collect(); torch.cuda.empty_cache()

    t_p4 = time.perf_counter()
    art_s = LV3.compile_and_prove_llm_v3(env, stmt_s, wit_s, engine=eng, queries=128)
    t_prove_s = time.perf_counter() - t_p4

    pub_s = stmt_s.public_inputs_bytes()
    pv_s, ps_s = VR2.decode_public_inputs(pub_s)
    _require(int(mc_s.geom.eos_id) not in pv_s and int(mc_s.geom.eos_id) not in ps_s[1], "S eos_id leaked!")
    _require(art_s.desc == indep_desc and art_s.circuit_root == indep_root, "S static circuit_root mismatch!")
    ok_d4, msg_d4, rs_ms4, py_ms4 = LV3.verify_llm_v3_dual(
        art_s, stmt_s, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    ok_w4, wasm_ms4, wasm_msg4 = _verify_wasm(
        art_s, stmt_s, expected_desc=indep_desc, expected_circuit_root=indep_root,
    )
    _require(ok_d4 and ok_w4, f"Honest {S_NAME} failed: {msg_d4} / {wasm_msg4}")
    assert_tri_verifier_under_3s(f"{S_NAME}-bf16-eos", rs_ms4, wasm_ms4, py_ms4)

    results["honest_runs"].append({
        "case": f"{S_NAME}-bf16-eos",
        "model": S_NAME, "finish_reason": 0,
        "n_prompt": len(full_prompt), "n_gen": len(gen_s_all),
        "reply_preview": tok.decode(vis_s),
        "trace_commit_s": round(t_trace_s, 3), "prove_s": round(t_prove_s, 3),
        "prover_engine": getattr(art_s, "prover_engine", "python"),
        "proof_bytes": len(art_s.container), "pub_bytes": len(pub_s), "desc_bytes": len(art_s.desc),
        "circuit_root_hex": indep_root.hex(),
        "independent_circuit_root_pinned": True,
        "desc_identical_to_primary": True, "eos_absent_from_pub_bytes": True,
        "rust_verified": True, "python_verified": True, "wasm_verified": ok_w4,
        "rust_verify_ms": round(rs_ms4, 2), "python_verify_ms": round(py_ms4, 2), "wasm_verify_ms": round(wasm_ms4, 2),
        "peak_rss_gib": round(_rss_gib(), 3), "peak_vram_gib": round(_vram_peak_gib(), 3),
    })
    print(
        f"[C1] Honest {S_NAME} VERIFIED <=3s! "
        f"Rust={rs_ms4:.1f}ms WASM={wasm_ms4:.1f}ms Py={py_ms4:.1f}ms prove={t_prove_s:.2f}s",
        flush=True,
    )

    results["summary"] = {
        "honest_passed": len(results["honest_runs"]),
        "honest_total": len(results["honest_runs"]),
        "all_verifiers_under_3s": True,
        "max_rust_verify_ms": max(r["rust_verify_ms"] for r in results["honest_runs"]),
        "max_wasm_verify_ms": max(r["wasm_verify_ms"] for r in results["honest_runs"]),
        "max_python_verify_ms": max(r["python_verify_ms"] for r in results["honest_runs"]),
        "attacks_rejected": sum(1 for r in results["cheating_matrix"] if r["rejected"] and r.get("rust_wasm_and_python_agreed_reject")),
        "attacks_total": len(results["cheating_matrix"]),
        "architecture_zk_identical_desc": True,
        "pub_bytes_zero_eos_leak": True,
        "leaf_manifest_100pct_reconciled": True,
    }
    results["summary"]["escaped_attacks"] = list(escaped)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(results, indent=2) + "\n")
    _require(results["summary"]["attacks_rejected"] == results["summary"]["attacks_total"] == 14,
             f"Not all 14 attacks rejected across Rust+WASM+Python (escaped: {escaped}); receipt written to {args.out}")
    print(f"[C1] ALL 14 ATTACKS REJECTED ACROSS RUST+WASM+PYTHON & ALL HONEST RUNS VERIFIED <=3.0s -> wrote {args.out}", flush=True)


if __name__ == "__main__":
    main()
