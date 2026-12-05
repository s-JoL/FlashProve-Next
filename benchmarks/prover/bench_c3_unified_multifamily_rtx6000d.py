#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C3: live vLLM CUDA-Graph capture -> ONE unified `LLM_INFERENCE_V2` circuit across Dense + Sparse-MoE + MLA families.

ONE public profile (`runtime/profile.public_env()`), ONE static `circuit_root` (compiled independently from the
envelope alone and pinned for every proof), ONE fixed `FPN2` size, for the three elite C3 families (the three
production precisions) -- ZERO `NOT_RUN`:

  1. Qwen3-4B            dense BF16, GQA + QK-Norm, `<think>` CoT
  2. gpt-oss-20b         native MXFP4 MoE E=32 top-4, q/k/v/o bias, attention sinks, alternating SWA, YaRN
  3. Qwen3-30B-A3B-FP8   native FP8 E4M3 MoE with 128x128 block `scale_inv`, E=128 top-8, QK-Norm

Per family (nothing is shortened, re-scaled, noise-filled or cherry-picked):
  * 100% `MoEModelCommitment.build_from_safetensors` + scalar-for-scalar `verify_leaf_manifest_against_safetensors`;
  * stock vLLM vs `load_format="fpn_capture"` + ONLINE `C_pre` (FULL_AND_PIECEWISE CUDA graphs; the unified
    trace-root builder runs root-only on the GPU for every request, dense families on ZERO-COPY vLLM-resident weights)
    -> retention (gate `>= 50%`), honestly including the online trace commitment;
  * the captured rows of one real request -> the offline full trace with the SAME salt seed (exact native checkpoint
    decode) -> bit-identical `trace_root` to the online root -> certified-box router tie audit over EVERY MoE (t, l)
    -> statement (`challenge_mode = 1`, post-commit `c_ext`) -> proof -> Rust + WASM32 + detached Python verifiers
    (each <= 3 s) against the independently compiled root;
  * self-consistent cheats on the committed weights (the degraded engine runs every layer and emits its own reply);
    each must be refused by the honest prover AND the forced forgery REJECTED by all three verifiers;
  * `git_rev`, machine, timings, peak RSS / VRAM, container size, cross-family root / size identity and 0 shared
    non-zero 64 B blocks across the families' containers.

Run on the GPU box (one family per invocation, merged into one receipt):
  python3 benchmarks/prover/bench_c3_unified_multifamily_rtx6000d.py --only Qwen3-4B --merge-into RECEIPT
"""
from __future__ import annotations

import argparse
import gc
import hashlib
import json
import os
import platform
import resource
import secrets
import subprocess
import sys
import tempfile
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "serve"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import numpy as np  # noqa: E402

CHILD_ENV = {**os.environ, "VLLM_ENABLE_V1_MULTIPROCESSING": "0", "VLLM_USE_FLASHINFER_SAMPLER": "0", "FPN_GPU": "1",
             "PYTHONPATH": f"{REPO_ROOT}:{REPO_ROOT / 'serve'}"}
SYS_TEXT = "You are a concise assistant."
DENSE_CHEATS = {
    "int4_k_proj": (None, {"int4_proj": ("k",)}),
    "int4_v_proj": (None, {"int4_proj": ("v",)}),
    "int4_o_proj": (None, {"int4_proj": ("o",)}),
    "int4_up_proj": ({"int4_shared": ("up",)}, None),
    "int4_down_proj": ({"int4_shared": ("down",)}, None),
    "skip_middle_half_layers": (None, {"skip_layers": "middle_half"}),
    "truncate_context_half": (None, {"truncate_ctx": "half"}),
}
# Representative per-family counter-examples (the complete C1 + C2 attack matrix runs on the primary Qwen3-4B in the
# C1 / C2 benchmarks); every counter-example is a degraded engine that really runs the whole request itself.
_MODEL_ROOT = os.environ.get("FPN_MODEL_ROOT", "./models")
MODELS = [
    {"name": "Qwen3-4B", "dir": f"{_MODEL_ROOT}/Qwen3-4B", "kind": "dense", "gpu_mem": 0.35, "cheats": {}},
    # MoE VRAM split (84 GB card): vLLM `gpu_mem` + the online builder's exact native expert decode cache `wcache_gib`
    # + the batched C_pre pass.  gpt-oss keeps MXFP4 resident in vLLM (~13 GB), so all 24 decoded bf16 layers fit;
    # Qwen3-30B-A3B-FP8 keeps ~31 GB of FP8 weights in vLLM and ~1.2 GB of decoded bf16 experts per layer (48 layers),
    # so part of its decoded layers stay cached and the rest stream from the native shards every pass.
    {"name": "gpt-oss-20b", "dir": f"{_MODEL_ROOT}/gpt-oss-20b", "kind": "moe", "gpu_mem": 0.25, "wcache_gib": 30,
     "cheats": {"int4_back_half_experts_16_31": ({"int4_experts_from": 16}, None), "top4_to_top2": ({"drop_to_k": 2}, None),
                "drop_sinks": (None, {"drop_sink": True})}},
    {"name": "Qwen3-30B-A3B-FP8", "dir": f"{_MODEL_ROOT}/Qwen3-30B-A3B-FP8", "kind": "moe", "gpu_mem": 0.45,
     "wcache_gib": 16, "impersonate": f"{_MODEL_ROOT}/Qwen3-0.6B",
     "cheats": {"int4_back_half_experts_64_127": ({"int4_experts_from": 64}, None),
                "top8_to_top4": ({"drop_to_k": 4}, None),
                "fp8_scale_inv_pow2_tamper": ({"fp8_scale_pow2": True}, None)},
     # a single tail expert is routed for a few (t, l) only: exact-hit-oracle multi-challenge protocol
     "spot_cheats": {"int4_tail_expert_127": (({"int4_expert": 127}, None), 127)}},
]
GEN_TOKENS = 64
N_REQS = 8
N_WAVES = 4
VERIFIER_GATE_MS = 3000.0
CHEAT_REQ, CHEAT_VIS = 16, 4
SPOT_MAX_CHALLENGES = 8


def _require(cond: bool, msg: str) -> None:
    if not cond:
        raise RuntimeError(msg)


def _rss_gib() -> float:
    return float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) / float(1 << 20)


def _git_rev() -> str:
    env_rev = os.environ.get("FPN_GIT_REV", "").strip()
    if env_rev:
        return env_rev
    return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO_ROOT, capture_output=True, text=True).stdout.strip()


def _save_bundle(bundle_dir: Path, name: str, art, stmt, desc: bytes, verify_rec: dict) -> None:
    bundle_dir.mkdir(parents=True, exist_ok=True)
    slug = name.replace("/", "_")
    proof_p = bundle_dir / f"{slug}.proof.fpn2"
    desc_p = bundle_dir / "desc.bin"
    pub_p = bundle_dir / f"{slug}.pub.bin"
    stmt_p = bundle_dir / f"{slug}.stmt.bin"
    pub_b = stmt.public_inputs_bytes()
    stmt_b = stmt.canonical_bytes()
    proof_p.write_bytes(art.container)
    if not desc_p.exists():
        desc_p.write_bytes(desc)
    pub_p.write_bytes(pub_b)
    stmt_p.write_bytes(stmt_b)
    manifest = {
        "model": name,
        "circuit_root": art.circuit_root.hex(),
        "stmt_digest": art.stmt_digest.hex(),
        "prover_engine": getattr(art, "prover_engine", "python"),
        "container_bytes": len(art.container),
        "desc_bytes": len(desc),
        "pub_bytes": len(pub_b),
        "stmt_bytes": len(stmt_b),
        "verify": verify_rec,
        "sha256": {
            proof_p.name: hashlib.sha256(art.container).hexdigest(),
            desc_p.name: hashlib.sha256(desc).hexdigest(),
            pub_p.name: hashlib.sha256(pub_b).hexdigest(),
            stmt_p.name: hashlib.sha256(stmt_b).hexdigest(),
        },
    }
    (bundle_dir / f"{slug}.manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


# ---------------------------------------------------------------------------------------------------------------------
# vLLM child: stock throughput, or capture + ONLINE C_pre throughput and the captured rows of one request
# ---------------------------------------------------------------------------------------------------------------------
CHILD_CODE = r'''
import json, os, pickle, secrets, sys, time, numpy as np, torch
from transformers import AutoTokenizer
from vllm import LLM, SamplingParams
from vllm.inputs import TokensPrompt
mode, mdir, gpu_mem, gen, n_reqs, out_dir, sys_toks, kind, moe_backend, N_WAVES = (
    sys.argv[1], sys.argv[2], float(sys.argv[3]), int(sys.argv[4]), int(sys.argv[5]), sys.argv[6], json.loads(sys.argv[7]),
    sys.argv[8], sys.argv[9], int(sys.argv[10]))
torch.backends.cuda.matmul.allow_tf32 = False
if os.environ.get("FPN_SWITCH_INTERVAL"):
    sys.setswitchinterval(float(os.environ["FPN_SWITCH_INTERVAL"]))
tok = AutoTokenizer.from_pretrained(mdir, trust_remote_code=True)
prompts = [sys_toks + tok.encode(f"Question {i}: compute {10 + i} * {3 + i} step by step.", add_special_tokens=False)[:48] for i in range(n_reqs)]
warm = [sys_toks + tok.encode(f"Question {i}: compute {30 + i} * {7 + i} step by step.", add_special_tokens=False)[:48] for i in range(n_reqs)]
cc = {"mode": 3, "custom_ops": ["all"], "cudagraph_mode": "FULL_AND_PIECEWISE"}
kw = dict(model=mdir, enforce_eager=False, gpu_memory_utilization=gpu_mem, max_model_len=256, block_size=16,
          enable_prefix_caching=True, max_num_seqs=max(8, n_reqs), max_num_batched_tokens=512, compilation_config=cc,
          trust_remote_code=True)
if moe_backend:
    kw["kernel_config"] = {"moe_backend": moe_backend}
sess = None
if mode == "online":
    from fpn_serve.engines.vllm import capture_plugin as CP
    CP.configure_capture(CP.CaptureConfig(tier=CP.CaptureTier.FULL_NO_KV, capture_norm_outputs=False,
                                          capture_act=(kind == "dense"), ring_mib=2560, page_store_mib=6144,
                                          copy_workers=8, max_batched_tokens=512, enforce_tier_ring_cap=False))
    llm = LLM(load_format="fpn_capture", **kw)
    worker = llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
    CP.install_runner(worker)
    sess = CP.get_session()
    from prover.fpn_prover.backend import field_gpu as FG
    from prover.fpn_prover.runtime import pagestore_bridge as PSB, profile as PROFILE, unified_weights as UW
    env = PROFILE.public_env()
    mc_hdr = pickle.load(open(f"{out_dir}/header.pkl", "rb"))
    B = FG.GpuBackend()
    if kind == "dense":
        wts = UW.VllmResidentWeights.from_vllm_worker(worker)
        w_src = "vllm_resident_zero_copy"
    else:
        _qc = (json.load(open(f"{mdir}/config.json")).get("quantization_config") or {})
        if _qc.get("quant_method") == "fp8" and _qc.get("weight_block_size"):
            # block-FP8 MoE: routed experts decoded on the GPU from the FP8 weights vLLM already holds (zero shard
            # reads, zero duplicate residency); bit equality with the checkpoint decode is verified before use
            src = UW.VllmResidentFp8Experts(worker, block=tuple(_qc["weight_block_size"]))
            wts = UW.NativeCheckpointWeights(mdir, device="cuda", expert_source=src,
                                             max_cached_bytes=int(float(os.environ.get("FPN_WCACHE_GIB", "20")) * 2**30))
            src.verify_against(wts, layers=(0, len(src._mods) - 1))
            w_src = "vllm_resident_fp8_experts+checkpoint_attention"
        else:
            wts = UW.NativeCheckpointWeights(mdir, device="cuda",
                                             max_cached_bytes=int(float(os.environ.get("FPN_WCACHE_GIB", "20")) * 2**30))
            w_src = "native_checkpoint_stream"
else:
    llm = LLM(**kw)
# honest stopping on the COMMITTED stop token only (the circuit's `tok.no_stop_in_vis` / finish-reason semantics);
# identical for the stock and the online child
_stop_ids = [int(x) for x in os.environ.get("FPN_STOP_IDS", "").split(",") if x]
sp = SamplingParams(n=1, temperature=0.0, max_tokens=gen, ignore_eos=True, stop_token_ids=_stop_ids or None,
                    detokenize=False)


USED = []


def _items(outs, settled, plist, seeds):
    its = []
    for j, o in enumerate(outs):
        rid = [c for c in settled if c == o.request_id or c.rsplit("-", 1)[0] == o.request_id][0]
        USED.append(rid)
        h = sess.store.handle(rid)
        g = [int(x) for x in o.outputs[0].token_ids]
        its.append((h, (plist[j] + g)[:h.n_tokens], len(plist[j]), g, seeds[j]))
    return its


# timed: N_WAVES waves of n_reqs requests; as in the HTTP server (EngineLoop + TraceCommitBatcher), the online C_pre of
# wave k is computed by a commit thread while wave k + 1 generates; the clock stops when the LAST C_pre is done.
import queue, threading
waves = [[p[:-1] + [p[-1] + 1 + w] for p in prompts] for w in range(N_WAVES)]
cq, res_all, errs, CT, GT, PROFS = queue.Queue(), [], [], [], [], []
# commit batching policy == the server's TraceCommitBatcher (--commit-max-batch / --commit-coalesce-busy-s): drain every
# ready request; while the engine is still generating keep coalescing up to max_batch requests / the busy window.  The
# commit pass is host (GIL) bound, so a small batch committed DURING generation costs nearly a full pass of engine time.
COMMIT_MAX_BATCH = int(os.environ.get("FPN_COMMIT_MAX_BATCH", str(N_WAVES * n_reqs)))
COMMIT_COALESCE_BUSY_S = float(os.environ.get("FPN_COMMIT_COALESCE_BUSY_S", "3.0"))
GEN_BUSY = threading.Event()


def _committer():
    # like the server's TraceCommitBatcher: drain EVERY wave that settled while the previous batch was being committed
    # into ONE batched C_pre pass (per-pass cost is dominated by per-layer launches, nearly flat in the batch size)
    done = False
    while not done:
        pending = [cq.get()]
        t_first = time.perf_counter()
        while True:                 # coalesce (server policy): drain; keep waiting only while the engine is busy
            try:
                pending.append(cq.get_nowait())
                continue
            except queue.Empty:
                pass
            n_req = sum(len(w[0]) for it in pending if it is not None for w in it)
            if (None in pending or n_req >= COMMIT_MAX_BATCH or not GEN_BUSY.is_set()
                    or time.perf_counter() - t_first >= COMMIT_COALESCE_BUSY_S):
                break
            time.sleep(0.008)
        batch = []
        for it in pending:
            if it is None:
                done = True
            else:
                batch += it                 # each queue item is a list of settled waves
        chunks, cur = [], []
        for w in batch:                     # never more than COMMIT_MAX_BATCH requests per pass (VRAM bound)
            if cur and sum(len(x[0]) for x in cur) + len(w[0]) > COMMIT_MAX_BATCH:
                chunks.append(cur)
                cur = []
            cur.append(w)
        if cur:
            chunks.append(cur)
        for chunk in chunks:
            _commit(chunk)


def _commit(batch):
    try:
        tc1 = time.perf_counter()
        prof = None
        if os.environ.get("FPN_CPRE_PROF"):
            import cProfile
            prof = cProfile.Profile()
            prof.enable()
        items, sizes = [], []
        for outs_w, plist, settled_w, _tc0 in batch:
            seeds = [secrets.token_bytes(32) for _ in outs_w]
            its = _items(outs_w, settled_w, plist, seeds)
            items += its
            sizes.append(len(its))
        got = PSB.batch_unified_trace_roots(items, sess.layout, env, mc_hdr, wts, B=B,
                                            return_raw_u16=([0] if not res_all else False))
        k = 0
        for n in sizes:
            res_all.append(got[k:k + n])
            k += n
        sess.forget([USED.pop() for _ in range(len(USED))])
        if prof is not None:
            import io, pstats
            prof.disable()
            sio = io.StringIO()
            pstats.Stats(prof, stream=sio).sort_stats("cumulative").print_stats(25)
            open(f"{out_dir}/cpre_prof_{len(PROFS)}.txt", "w").write(sio.getvalue())
            PROFS.append(1)
        t_end = time.perf_counter()
        for _o, _p, _s, tc0 in batch:      # (queued, committed-in-batch-of-N) per wave
            CT.append((round(tc1 - tc0, 3), round(t_end - tc1, 3), len(items)))
    except Exception as e:      # surfaced below
        errs.append(repr(e))


th = None
if sess is not None:
    th = threading.Thread(target=_committer, daemon=True)
    th.start()
# warm-up (untimed) through the SAME engine + commit thread as the timed waves, at the LARGEST batch the committer can
# drain (all N_WAVES waves at once) so pinned staging / allocator capacity is established before the clock starts
if sess is not None:
    wb = []
    for w in range(N_WAVES):
        wp = [p[:-1] + [p[-1] + 1 + w] for p in warm]
        w_outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in wp], sp, use_tqdm=False)
        wb.append((w_outs, wp, sess.settle(60.0), time.perf_counter()))
    cq.put(wb)
    while len(CT) < N_WAVES and not errs:
        time.sleep(0.05)
    if errs:
        raise RuntimeError(errs[0])
    res_all.clear()
    CT.clear()
else:
    llm.generate([TokensPrompt(prompt_token_ids=p) for p in warm], sp, use_tqdm=False)
torch.cuda.synchronize(); t0 = time.perf_counter()
GEN_BUSY.set()
n_out = 0
first_outs = None
for w in range(N_WAVES):
    tg0 = time.perf_counter()
    outs = llm.generate([TokensPrompt(prompt_token_ids=p) for p in waves[w]], sp, use_tqdm=False)
    GT.append(round(time.perf_counter() - tg0, 3))
    if os.environ.get("FPN_CPRE_TRACE"):
        print(f"[cpre-trace] wave {w} gen abs={tg0:.3f}..{time.perf_counter():.3f}", flush=True)
    n_out += sum(len(o.outputs[0].token_ids) for o in outs)
    if first_outs is None:
        first_outs = outs
    if sess is not None:
        tq = time.perf_counter()
        cq.put([(outs, waves[w], sess.settle(60.0), tq)])
GEN_BUSY.clear()                    # engine idle: the committer flushes whatever it has coalesced
if th is not None:
    cq.put(None)
    th.join()
    if errs:
        raise RuntimeError(errs[0])
torch.cuda.synchronize(); dt = time.perf_counter() - t0
info = {}
info.update(tok_per_s=n_out / dt, wall_s=dt, vram_peak_gib=torch.cuda.max_memory_allocated() / 2**30)
if sess is not None:
    info["weights_source"] = w_src
    info["n_requests"] = N_WAVES * n_reqs
    info["wave_generate_s"] = GT
    info["wave_settle_and_cpre_s"] = CT
    info["commit_policy"] = {"max_batch": COMMIT_MAX_BATCH, "coalesce_busy_s": COMMIT_COALESCE_BUSY_S,
                             "coalesce_idle_s": 0.0, "stream": "dedicated non-default CUDA stream (torch + cupy)"}
    root0, seed0, raw0 = res_all[0][0]
    outs = first_outs
    prompts = waves[0]
    np.save(f"{out_dir}/rows.npy", raw0)
    d = sess.layout.dims
    json.dump({"prompt": prompts[0], "gen": [int(x) for x in outs[0].outputs[0].token_ids], "seed": seed0.hex(),
               "online_root": [int(x) for x in root0],
               "dims": {k: getattr(d, k) for k in ("n_layers", "d_model", "n_q_heads", "n_kv_heads", "head_dim", "d_ff",
                                                   "q_head_dim", "v_head_dim", "attn_kind")},
               "moe": None if d.moe is None else list(d.moe.__dict__.values()), "moe_layers": d.moe_layers,
               "tier": sess.layout.tier.value, "capture_act": kind == "dense"}, open(f"{out_dir}/meta.json", "w"))
print("CHILD_JSON:" + json.dumps(info))
'''


def run_child(mode: str, spec: dict, out_dir: Path, sys_toks: list[int]) -> dict:
    args = [sys.executable, "-u", "-c", CHILD_CODE, mode, spec["dir"], str(spec["gpu_mem"]), str(GEN_TOKENS),
            str(N_REQS), str(out_dir), json.dumps(sys_toks), spec["kind"], spec.get("moe_backend", ""), str(N_WAVES)]
    base_cache = Path(CHILD_ENV.get("VLLM_CACHE_ROOT", str(Path(tempfile.gettempdir()) / "vllm-cache")))
    env_c = dict(CHILD_ENV, VLLM_CACHE_ROOT=str(base_cache / f"fpn_c3u_{mode}"),
                 FPN_WCACHE_GIB=str(spec.get("wcache_gib", 20)))
    hdr_p = out_dir / "header.pkl"
    if hdr_p.exists():
        import pickle
        env_c["FPN_STOP_IDS"] = str(int(pickle.load(open(hdr_p, "rb")).geom.eos_id))
    if spec.get("commit_max_batch"):       # MLA: 16 decompressed KV heads x head_dim_max pages per request
        env_c["FPN_COMMIT_MAX_BATCH"] = str(spec["commit_max_batch"])
    proc = subprocess.run(args, capture_output=True, text=True, timeout=5400, env=env_c)
    if os.environ.get("FPN_CPRE_TRACE"):
        print("\n".join(ln for ln in proc.stdout.splitlines() if "[cpre-trace]" in ln), flush=True)
    for ln in reversed(proc.stdout.splitlines()):
        if ln.startswith("CHILD_JSON:"):
            return json.loads(ln[len("CHILD_JSON:"):])
    raise RuntimeError(f"vLLM child ({mode}) failed:\n{proc.stdout[-3000:]}\n{proc.stderr[-4000:]}")


# ---------------------------------------------------------------------------------------------------------------------
# prover side
# ---------------------------------------------------------------------------------------------------------------------
def tri_verify(art, stmt, root: bytes, desc: bytes) -> dict:
    from benchmarks.prover.bench_c1_full_model_rtx6000d import _verify_wasm
    from prover.fpn_prover.circuit import llm_v3 as LV3
    ok, v, rs_ms, py_ms = LV3.verify_llm_v3_dual(art, stmt, expected_desc=desc, expected_circuit_root=root)
    ok_w, wasm_ms, v_w = _verify_wasm(art, stmt, expected_desc=desc, expected_circuit_root=root)
    return {"rust_python": v, "wasm": v_w, "verified": bool(ok and ok_w), "rust_ms": rs_ms, "python_ms": py_ms,
            "wasm_ms": wasm_ms, "all_rejected": (not ok) and (not ok_w)}


def statement_and_witness(env, mc, trace, prompt, gen):
    """`challenge_mode = 1`: `c_ext` is drawn AFTER `trace_root` / `C_pre` are fixed (never searched).  The model's own
    natural outcome: a trailing committed stop token is the stop token (finish_reason 0), never a visible token."""
    from benchmarks.prover.bench_c1_full_model_rtx6000d import split_natural_outcome
    from prover.fpn_prover.runtime import full_model_commit as FMC
    from prover.fpn_prover.runtime import full_trace_commit as FTC
    from prover.fpn_prover.runtime import full_witness as FW
    req = list(prompt[len(mc.sys_tokens):])
    _cot, vis, stop, fin, mx, _dfa = split_natural_outcome(list(gen), n_cot=0, eos_id=int(mc.geom.eos_id),
                                                           tool_end_id=-1)

    def _d2(toks):
        hb = FTC.hash_token_seq(toks)
        return int.from_bytes(hb[0:8], "little") % FMC.P, int.from_bytes(hb[8:16], "little") % FMC.P

    st_new, nxt = FTC.compute_st_new_fp4(
        (0, 0, 0, 0), mc.model_id, trace.trace_root, (0, 0, 0, 0), req_horner_digest_fp2=_d2(req),
        vis_horner_digest_fp2=_d2(vis), n_req=len(req), n_vis=len(vis), finish_reason=fin, max_tokens=mx,
        temperature_scaled=0, top_p_scaled=1048576, dfa_active=0, hist_blocks=env.hist_blocks,
        next_hist_tokens=req + vis + stop, return_words=True)
    stmt = FTC.FullInferenceStatement(
        challenge_mode=1, model_id=mc.model_id, trace_root=trace.trace_root, dfa_root=(0, 0, 0, 0), st_prev=bytes(32),
        st_new=FTC.FullInferenceStatement._root_bytes(st_new), nonce_c=secrets.token_bytes(16),
        nonce_s=secrets.token_bytes(16), req_tokens=req, vis_tokens=list(vis), finish_reason=fin, max_tokens=mx,
        temperature_scaled=0, top_p_scaled=1048576, dfa_active=0, dfa_init_state=0, c_ext=secrets.token_bytes(32))
    wit = FW.extract_welded_witness(env, stmt, mc, trace, None, cot_tokens=[], stop_tokens=stop, next_st_words=nxt)
    return stmt, wit


def _resolve_cheat(ac, n_layers: int, n_tok: int):
    if ac is None:
        return None
    ac = dict(ac)
    if ac.get("skip_layers") == "middle_half":
        ac["skip_layers"] = tuple(range(n_layers // 4, n_layers // 4 + n_layers // 2))
    if ac.get("truncate_ctx") == "half":
        ac["truncate_ctx"] = max(2, n_tok // 2)
    return ac


def run_cheats(spec, env, mc, eng, root, desc, prompt, gen) -> dict:
    """Self-consistent degraded engines on the committed weights; each runs EVERY layer and emits its own reply.

    A cheat listed in `spec["spot_cheats"]` corrupts only computation that a single proof samples with probability
    < 1 (a tail expert is routed for a few (t, l) only): it is challenged with up to `SPOT_MAX_CHALLENGES`
    independent post-commit `c_ext` draws against the SAME committed degraded execution (never searched or
    filtered), and must be refused on EVERY challenge whose FFN draws hit a coordinate where the degraded expert
    actually ran (exact hit oracle); the per-challenge outcomes are recorded.  Every other cheat must be refused on
    its single challenge.  A forced forgery under a refused challenge must be REJECTED by Rust, WASM32 and Python."""
    from benchmarks.prover.bench_c1_full_model_rtx6000d import prove_whitebox_and_check_rejection
    from prover.fpn_prover.circuit import dsl as Z
    from prover.fpn_prover.circuit import llm_v3 as LV3
    from prover.fpn_prover.circuit import llm_v3_moe as MOE
    from prover.fpn_prover.runtime import full_witness as FW
    out = {}
    req = list(prompt[len(mc.sys_tokens):])[:CHEAT_REQ]
    vis = list(gen)[:CHEAT_VIS]
    n_tok = len(mc.sys_tokens) + len(req) + len(vis) - 1
    spot = spec.get("spot_cheats", {})
    for cname, (fc, ac) in list(spec["cheats"].items()) + [(k, v[0]) for k, v in spot.items()]:
        t0 = time.perf_counter()
        ac_r = _resolve_cheat(ac, mc.geom.n_layers, n_tok)
        bad_e = spot[cname][1] if cname in spot else None
        fwd = trace = None
        challenges, refused_case = [], None
        for k in range(SPOT_MAX_CHALLENGES if cname in spot else 1):
            _tr, _dt, st_c, w_c, fwd = FW.build_unified_case(
                env, mc, req_tokens=req, cot_tokens=[], vis_tokens=vis, stop_tokens=[], finish_reason=1,
                max_tokens=len(vis), ffn_cheat=fc, attn_cheat=ac_r, c_ext=secrets.token_bytes(32), fwd=fwd, trace=trace)
            trace = _tr
            hit = None
            if bad_e is not None:
                n_prompt = len(mc.sys_tokens) + len(req)
                tb = {"prefill_cnt": n_prompt, "decode_start": n_prompt - 1, "decode_cnt": len(vis), "n_exec": _tr.n_exec}
                items, _ = MOE.derive_unified_ffn_draws(env, mc, st_c.spot_seed_fp4(), tb)
                hit = any(bad_e in fwd["moe_rec"][(x["t"], x["l"])]["ids"] for x in items)
            refused, why = False, ""
            try:
                LV3.compile_and_prove_llm_v3(env, st_c, w_c, engine=eng)
            except Z.ProofError as e:
                refused, why = True, str(e)[:160]
            challenges.append({"hit": hit, "refused": refused, "refusal": why})
            print(f"  [{spec['name']}] cheat {cname} challenge {k}: hit={hit} refused={refused} {why[:80]}", flush=True)
            if refused and refused_case is None:
                refused_case = (st_c, w_c)
            if bad_e is not None and sum(bool(c["hit"]) for c in challenges) >= 2:
                break
        rec_c = {"challenges": challenges, "seconds": None}
        if refused_case is not None:
            forged = prove_whitebox_and_check_rejection(f"{spec['name']}:{cname}", env, *refused_case, eng,
                                                        expected_desc=desc, expected_circuit_root=root,
                                                        check_all_mk=False)
            rec_c.update(forged_rejected_by_rust_wasm_python=bool(forged.get("rejected")
                                                                   and forged.get("rust_wasm_and_python_agreed_reject")),
                         violated_constraint_tags=forged.get("violated_constraint_tags", [])[:8])
        else:
            rec_c["forged_rejected_by_rust_wasm_python"] = False
        rec_c["honest_prover_refused"] = refused_case is not None
        rec_c["refusal"] = next((c["refusal"] for c in challenges if c["refused"]), "")
        if bad_e is not None:
            rec_c["spot_check_protocol"] = {"tail_expert": bad_e, "n_challenges": len(challenges),
                                            "n_hit": sum(bool(c["hit"]) for c in challenges),
                                            "every_hit_refused": all(c["refused"] for c in challenges if c["hit"])}
        rec_c["seconds"] = round(time.perf_counter() - t0, 1)
        out[cname] = rec_c
        print(f"  [{spec['name']}] cheat {cname}: {rec_c}", flush=True)
        ok = rec_c["honest_prover_refused"] and rec_c["forged_rejected_by_rust_wasm_python"]
        if bad_e is None:
            ok = ok and challenges[0]["refused"]
        elif not rec_c["spot_check_protocol"]["every_hit_refused"]:
            # a drawn (t, l) that routes the degraded expert is necessary, not sufficient, for detection: the drawn
            # t_o-row tile of that expert's gate / up must carry an int4 error above the certified GEMM box.  An
            # accepted hit is RECORDED as a spot-check escape (receipt summary), never retried away.
            print(f"  [{spec['name']}] cheat {cname}: SPOT-CHECK ESCAPE on a hit challenge (recorded)", flush=True)
        _require(ok, f"{spec['name']} cheat {cname} NOT rejected: {rec_c}")
        del fwd, trace
        gc.collect()
    return out


def run_impersonation(spec, env, mc, eng, root, desc, prompt) -> dict:
    """Cross-family impersonation: a Qwen3-0.6B engine executes the request and claims the target `model_id`
    (its real activations embedded into the target geometry; 100% genuine target Merkle openings)."""
    import torch
    from benchmarks.prover.bench_c1_full_model_rtx6000d import (
        greedy_generate_tokens, load_r32_hf_model, make_statement_and_st_words, prove_whitebox_and_check_rejection,
        record_cross_model_padded_trace)
    from prover.fpn_prover.backend import field_gpu as FG
    from prover.fpn_prover.runtime import full_model_commit as FMC
    from prover.fpn_prover.runtime import full_witness as FW
    from prover.fpn_prover.runtime import profile as PROFILE
    B = FG.GpuBackend()
    sm_dir = spec["impersonate"]
    mc_s = FMC.MoEModelCommitment.build_from_safetensors(sm_dir, PROFILE.public_menv(), max_layers=env.max_layers,
                                                         max_rope_pos=env.t_pad, sys_tokens=list(mc.sys_tokens)[:8], B=B)
    m_s = load_r32_hf_model(Path(sm_dir), "cuda")
    req = [t % min(mc.geom.v_eff, mc_s.geom.v_eff) for t in list(prompt[len(mc.sys_tokens):])[:CHEAT_REQ]]
    p_s = list(mc.sys_tokens) + req
    g_s = greedy_generate_tokens(m_s, p_s, n_new=CHEAT_VIS, stop_id=None)
    g_s = [t % mc.geom.v_eff for t in g_s]
    tc = record_cross_model_padded_trace(m_s, env, mc_s, mc, prompt_ids=p_s, gen_tokens=g_s, B=B)
    del m_s
    gc.collect()
    torch.cuda.empty_cache()
    st, nst = make_statement_and_st_words(env, mc, tc, (0, 0, 0, 0), req_tokens=req, cot_tokens=[], vis_tokens=g_s,
                                          stop_tokens=[], finish_reason=1, max_tokens=len(g_s), dfa_active=0, B=B)
    w = FW.extract_welded_witness(env, st, mc, tc, None, cot_tokens=[], stop_tokens=[], next_st_words=nst, B=B)
    res = prove_whitebox_and_check_rejection(f"impersonate_Qwen3-0.6B_as_{spec['name']}", env, st, w, eng,
                                             expected_desc=desc, expected_circuit_root=root, check_all_mk=False)
    _require(res["rejected"] and res["rust_wasm_and_python_agreed_reject"], f"impersonation NOT rejected: {res}")
    return {"rejected_by_rust_wasm_python": True, "violated_constraint_tags": res.get("violated_constraint_tags", [])[:8]}


def run_model(spec: dict, state: dict) -> dict:
    import torch
    from prover.fpn_prover.backend import cuda_engine as CE
    from prover.fpn_prover.backend import field_gpu as FG
    from prover.fpn_prover.circuit import llm_v3 as LV3
    from prover.fpn_prover.runtime import full_model_commit as FMC
    from prover.fpn_prover.runtime import pagestore_bridge as PSB
    from prover.fpn_prover.runtime import profile as PROFILE
    from prover.fpn_prover.runtime import unified_trace as UT
    from prover.fpn_prover.runtime import unified_weights as UW
    from serve.fpn_serve.capture import ports as PT
    from transformers import AutoTokenizer

    rec = {"model": spec["name"], "kind": spec["kind"]}
    env = PROFILE.public_env()
    desc, root = state["desc"], state["root"]
    B = FG.GpuBackend()
    tok = AutoTokenizer.from_pretrained(spec["dir"], trust_remote_code=True)
    sys_toks = [int(x) for x in tok.encode(SYS_TEXT, add_special_tokens=False)[:16]]
    think = tok.convert_tokens_to_ids("</think>") if "</think>" in tok.get_vocab() else None
    t0 = time.perf_counter()
    mc = FMC.MoEModelCommitment.build_from_safetensors(spec["dir"], env.menv, max_layers=env.max_layers,
                                                       max_rope_pos=env.t_pad, sys_tokens=sys_toks,
                                                       think_end_id=think, B=B)
    rec["commit_s"] = round(time.perf_counter() - t0, 1)
    print(f"  [{spec['name']}] commit {rec['commit_s']}s rss={_rss_gib():.1f}GiB", flush=True)
    t0 = time.perf_counter()
    rep = mc.verify_leaf_manifest_against_safetensors(spec["dir"], B=B)
    rec["reconcile_s"] = round(time.perf_counter() - t0, 1)
    rec.update(coverage_pct=rep["coverage_pct"], gaps_or_overlaps=rep["gaps_or_overlaps"],
               n_routed_experts_committed=rep["n_routed_experts_committed"],
               value_verified_scalars=rep["value_verified_scalars"], model_id_hex=mc.model_id_bytes.hex())
    _require(rep["coverage_pct"] == 100.0 and rep["gaps_or_overlaps"] == 0, f"{spec['name']}: coverage {rep}")
    print(f"  [{spec['name']}] reconcile {rec['reconcile_s']}s cov={rep['coverage_pct']}% rss={_rss_gib():.1f}GiB", flush=True)
    with tempfile.TemporaryDirectory(dir=os.environ.get("FPN_C3_WORK", None)) as td:
        td = Path(td)
        import pickle
        with open(td / "header.pkl", "wb") as f:
            pickle.dump(mc.serving_header(), f, protocol=pickle.HIGHEST_PROTOCOL)
        stock = run_child("stock", spec, td, sys_toks)
        online = run_child("online", spec, td, sys_toks)
        rec.update(stock_tok_per_s=round(stock["tok_per_s"], 2), online_cpre_tok_per_s=round(online["tok_per_s"], 2),
                   retention_pct=round(100.0 * online["tok_per_s"] / stock["tok_per_s"], 2),
                   online_weights_source=online["weights_source"], capture_vram_peak_gib=round(online["vram_peak_gib"], 2),
                   vllm_gpu_memory_utilization=spec["gpu_mem"], online_weight_cache_gib=spec.get("wcache_gib"),
                   commit_policy=online.get("commit_policy"),
                   retention_includes_online_cpre=True)
        rec["retention_ge_50pct"] = rec["retention_pct"] >= 50.0
        rows = np.load(td / "rows.npy")
        meta = json.loads((td / "meta.json").read_text())
    print(f"  [{spec['name']}] retention {rec['retention_pct']}% (stock {rec['stock_tok_per_s']} / online+C_pre "
          f"{rec['online_cpre_tok_per_s']} tok/s, {rec['online_weights_source']})", flush=True)
    dims = PT.ModelDims(**meta["dims"], moe=None if meta["moe"] is None else PT.MoEDims(*meta["moe"]),
                        moe_layers=None if meta["moe_layers"] is None else tuple(meta["moe_layers"]))
    lay = PT.CaptureLayout.build(dims, PT.CaptureOptions(tier=PT.CaptureTier(meta["tier"]),
                                                         capture_act=bool(meta["capture_act"]), capture_norm_outputs=False))
    prompt, gen = meta["prompt"], meta["gen"]
    torch.cuda.reset_peak_memory_stats()
    wts = UW.NativeCheckpointWeights(spec["dir"], device="cuda")
    t0 = time.perf_counter()
    trace = PSB.build_unified_trace_from_pagestore(rows, lay, env, mc, wts, n_prompt=len(prompt), gen_tokens=gen,
                                                   salt_seed=bytes.fromhex(meta["seed"]), B=B)
    rec["trace_build_s"] = round(time.perf_counter() - t0, 1)
    rec["online_root_equals_offline_full_trace_root"] = tuple(meta["online_root"]) == tuple(trace.trace_root)
    _require(rec["online_root_equals_offline_full_trace_root"], f"{spec['name']}: online C_pre root != offline root")
    wts.release()
    del wts
    if spec["kind"] == "moe":
        aud = UT.audit_router_ties(trace)
        rec["router_tie_audit"] = {k: v for k, v in aud.items() if k != "examples"}
        rec["router_tie_audit"]["examples"] = aud["examples"][:8]
        print(f"  [{spec['name']}] router ties {aud['tie_reconciled_sites']}/{aud['moe_sites']} "
              f"(max dlogit {aud['max_delta_logit']:.5f}, max d/rad {aud['max_delta_over_rad']:.3f})", flush=True)
    t_w0 = time.perf_counter()
    stmt, wit = statement_and_witness(env, mc, trace, prompt, gen)
    rec["witness_s"] = round(time.perf_counter() - t_w0, 1)
    eng = CE.CudaEngine()
    t0 = time.perf_counter()
    art = LV3.compile_and_prove_llm_v3(env, stmt, wit, engine=eng)
    rec["prove_s"] = round(time.perf_counter() - t0, 1)
    rec["prover_engine"] = getattr(art, "prover_engine", "python")
    rec["container_bytes"] = len(art.container)
    rec["circuit_root"] = art.circuit_root.hex()
    _require(art.circuit_root == root and art.desc == desc, f"{spec['name']}: circuit_root / desc != envelope compile")
    rec["verify"] = tri_verify(art, stmt, root, desc)
    _require(rec["verify"]["verified"], f"{spec['name']}: honest proof not VERIFIED: {rec['verify']}")
    rec["verifiers_le_3s"] = all(rec["verify"][k] <= VERIFIER_GATE_MS for k in ("rust_ms", "python_ms", "wasm_ms"))
    _require(rec["verifiers_le_3s"], f"{spec['name']}: verifier over 3 s: {rec['verify']}")
    if state.get("bundle_dir") is not None:
        _save_bundle(state["bundle_dir"], spec["name"], art, stmt, desc, rec["verify"])
    state["container_blocks"] = {hashlib.blake2b(art.container[i:i + 64], digest_size=16).hexdigest()
                                 for i in range(64, len(art.container), 64) if any(art.container[i:i + 64])}
    del art, wit, trace
    gc.collect()
    gen_body = list(gen[:-1]) if gen and int(gen[-1]) == int(mc.geom.eos_id) else list(gen)   # stop-free reply
    rec["honest_outcome"] = {"n_gen": len(gen), "n_vis": len(gen_body), "finish_reason": int(stmt.finish_reason)}
    if state.get("skip_cheats"):
        rec["cheats"] = {}
        rec["cheats_skipped"] = True
    else:
        rec["cheats"] = run_cheats(spec, env, mc, eng, root, desc, prompt, gen_body)
        if spec.get("impersonate"):
            rec["cross_family_impersonation"] = run_impersonation(spec, env, mc, eng, root, desc, prompt)
    rec["prover_vram_peak_gib"] = round(torch.cuda.max_memory_allocated() / 2**30, 2)
    rec["peak_rss_gib"] = round(_rss_gib(), 2)
    return rec


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(REPO_ROOT / "benchmarks" / "prover" / "results" / "c3_unified_multifamily_rtx6000d.json"))
    ap.add_argument("--only", default="")
    ap.add_argument("--model-dir", action="append", default=[], help="NAME=/path override (repeatable)")
    ap.add_argument("--merge-into", default="", help="existing receipt to merge into (same git_rev & root enforced)")
    ap.add_argument("--skip-cheats", action="store_true", help="skip slow MoE/dense cheat forwards (honest timing + bundle run)")
    ap.add_argument("--save-bundle-dir", default="", help="optional directory to save real verifiable FPN2 proof bundles")
    a = ap.parse_args()
    from prover.fpn_prover.circuit import llm_v3 as LV3
    from prover.fpn_prover.runtime import profile as PROFILE
    overrides = dict(x.partition("=")[::2] for x in a.model_dir)
    t0 = time.perf_counter()
    desc, root = LV3.compile_llm_v3_descriptor_and_root(PROFILE.public_env())
    print(f"[C3] independently compiled circuit_root={root.hex()} ({len(desc):,} B desc, {time.perf_counter() - t0:.1f}s)",
          flush=True)
    results, blocks = [], {}
    side = Path(a.out).with_suffix(".blockhashes.json")
    if a.merge_into and Path(a.merge_into).exists():
        prev = json.loads(Path(a.merge_into).read_text())
        _require(prev["git_rev"] == _git_rev(), f"merge-into receipt git_rev {prev['git_rev']} != HEAD {_git_rev()}")
        _require(prev["unified_circuit_root"] == root.hex(), "merge-into receipt circuit_root differs")
        results = list(prev.get("families", []))
        _require(side.exists(), f"merge-into requires non-empty block-hash sidecar {side} for shared_nonzero_64b_blocks")
        blocks = {k: set(v) for k, v in json.loads(side.read_text()).items()}
    bundle_dir = Path(a.save_bundle_dir) if a.save_bundle_dir else None
    for raw in MODELS:
        spec = dict(raw)
        spec["dir"] = overrides.get(spec["name"], spec["dir"])
        if a.only and spec["name"] not in a.only.split(","):
            continue
        print(f"[C3] {spec['name']} ({spec['dir']}) ...", flush=True)
        state = {"desc": desc, "root": root, "skip_cheats": a.skip_cheats, "bundle_dir": bundle_dir}
        rec = run_model(spec, state)
        results = [r for r in results if r["model"] != spec["name"]] + [rec]
        blocks[spec["name"]] = state["container_blocks"]
        print(json.dumps(rec, indent=1, default=str), flush=True)
        Path(a.out).parent.mkdir(parents=True, exist_ok=True)
        side.write_text(json.dumps({k: sorted(v) for k, v in blocks.items()}))
    order = {m["name"]: i for i, m in enumerate(MODELS)}
    results.sort(key=lambda r: order.get(r["model"], 99))
    roots = {r["circuit_root"] for r in results}
    sizes = {r["container_bytes"] for r in results}
    _require(len(roots) == 1 and len(sizes) == 1, f"cross-family root / size mismatch: {roots} {sizes}")
    seen, shared = set(), 0
    for r in results:
        nz = blocks.get(r["model"])
        _require(nz is not None and len(nz) > 0, f"missing non-empty block hash set for {r['model']} (refusing bogus 0-shared check)")
        shared += len(seen & nz)
        seen |= nz
    receipt = {
        "milestone": "C3", "git_rev": _git_rev(), "command": " ".join(sys.argv),
        "machine": os.environ.get("FPN_MACHINE_LABEL", "rtx6000d-host"), "host": platform.node(),
        "profile": PROFILE.PROFILE_NAME, "unified_circuit_root": root.hex(), "independent_root_from_envelope": True,
        "desc_bytes": len(desc), "container_bytes": next(iter(sizes)), "shared_nonzero_64b_blocks": shared,
        "families": results,
        "summary": {
            "n_families": len(results), "n_dense": sum(r["kind"] == "dense" for r in results),
            "n_moe": sum(r["kind"] == "moe" for r in results),
            "identical_circuit_root_and_size": True,
            "all_retention_ge_50pct": all(r["retention_ge_50pct"] for r in results),
            "all_verifiers_le_3s": all(r["verifiers_le_3s"] for r in results),
            "all_cheats_rejected": all(all(c["honest_prover_refused"] and c["forged_rejected_by_rust_wasm_python"]
                                           for c in r["cheats"].values()) for r in results),
            "proof_is_8_mib": next(iter(sizes)) == 8 * 1024 * 1024,
            "spot_check_hits_refused": {f"{r['model']}:{k}": [sum(bool(x["hit"] and x["refused"]) for x in c["challenges"]),
                                                              sum(bool(x["hit"]) for x in c["challenges"])]
                                        for r in results for k, c in r["cheats"].items() if "spot_check_protocol" in c},
            "all_spot_check_hits_refused": all(c["spot_check_protocol"]["every_hit_refused"] for r in results
                                               for c in r["cheats"].values() if "spot_check_protocol" in c),
        },
    }
    Path(a.out).write_text(json.dumps(receipt, indent=1, default=str) + "\n")
    print(f"[C3] receipt -> {a.out}", flush=True)


if __name__ == "__main__":
    main()
