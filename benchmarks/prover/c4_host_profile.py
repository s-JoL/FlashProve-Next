#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""C4 prover host-side profiling harness (RTX 6000D).

    prep    --model DIR --out DIR [--n 16] [--unified]    record n real HF requests (stmt, witness) + envelope
    profile --data DIR [--B 1] [--cprofile]               prove a cached batch with fine-grained stage timers

The prover needs only the public `FullInferenceEnvelope` and the per-request `(statement, witness)`
pairs, so `prep` records them once (real greedy generation + full HF trace + welded witness extraction,
exactly as `bench_c4_batch_ni_longctx_rtx6000d.py` does) and `profile` can be rerun on the cached data.
"""
from __future__ import annotations

import argparse
import cProfile
import gc
import io
import json
import os
import pickle
import pstats
import resource
import sys
import threading
import time
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[2]
for p in (REPO_ROOT, REPO_ROOT / "prover", REPO_ROOT / "serve"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))


def _cpu_s() -> float:
    ru = resource.getrusage(resource.RUSAGE_SELF)
    return float(ru.ru_utime + ru.ru_stime)


def _tree_cpu_s() -> float:
    """CPU core-seconds of this process + finished (waited) children + live children (lanes)."""
    ru = resource.getrusage(resource.RUSAGE_CHILDREN)
    tot = _cpu_s() + float(ru.ru_utime + ru.ru_stime)
    try:
        import psutil
        for ch in psutil.Process().children(recursive=True):
            try:
                t = ch.cpu_times()
                tot += float(t.user + t.system)
            except Exception:  # noqa: BLE001
                pass
    except ImportError:
        pass
    return tot


def _independent_root(env):
    """Envelope-only descriptor compiled in THIS process, independently of every prover instance."""
    from prover.fpn_prover.circuit import llm_v3 as LV3
    return LV3.compile_llm_v3_descriptor_and_root(env)


def full_verify(arts, sub, desc, root, wasm_n=0):
    """Rust + detached Python on every proof, isolated WASM32 on the first `wasm_n`, 0 shared non-zero 64 B blocks."""
    import hashlib
    from prover.fpn_prover.circuit import llm_v3 as LV3
    out = {"rust_ms": [], "python_ms": [], "wasm_ms": []}
    seen, shared = set(), 0
    for i, ((st_, _w), art) in enumerate(zip(sub, arts)):
        ok, msg, rs, py = LV3.verify_llm_v3_dual(art, st_, expected_desc=desc, expected_circuit_root=root)
        if not ok:
            raise RuntimeError(f"proof {i} verify failed: {msg}")
        out["rust_ms"].append(round(rs, 1))
        out["python_ms"].append(round(py, 1))
        if i < wasm_n:
            from benchmarks.prover.bench_c1_full_model_rtx6000d import _verify_wasm
            ok_w, ms_w, msg_w = _verify_wasm(art, st_, expected_desc=desc, expected_circuit_root=root)
            if not ok_w:
                raise RuntimeError(f"proof {i} WASM verify failed: {msg_w}")
            out["wasm_ms"].append(round(ms_w, 1))
        mv = memoryview(art.container)
        cur = {hashlib.blake2b(bytes(mv[o:o + 64]), digest_size=16).digest()
               for o in range(64, len(art.container), 64) if any(mv[o:o + 64])}
        shared += len(seen & cur)
        seen |= cur
    if shared:
        raise RuntimeError(f"{shared} shared non-zero 64B blocks across proofs")
    out["verified"] = len(arts)
    out["shared_nonzero_64b_blocks"] = shared
    out["proof_bytes"] = len(arts[0].container) if arts else 0
    return out


def make_env(menv, *, unified: bool, t_pad: int = 256, m: int = 8):
    from prover.fpn_prover.runtime import full_trace_commit as FTC
    kw = dict(
        menv=menv, tok_bits=9, t_pad=t_pad, max_q_heads=32,
        m_emb=t_pad, m_attn=m, m_mlp=m, m_gen=m,
        max_dfa_vis=32, hist_blocks=48,
        trace_tree_depth=22, dfa_state_bits=1, dfa_tree_depth=19,
    )
    del unified          # every envelope is the ONE unified circuit (kept for CLI compatibility)
    return FTC.FullInferenceEnvelope(**kw)


def cmd_prep(a):
    import numpy as np
    import torch
    from transformers import AutoTokenizer
    from prover.fpn_prover.backend import field_gpu as FG
    from prover.fpn_prover.circuit import poseidon2_merkle as P2M
    from prover.fpn_prover.runtime import full_model_commit as FMC, full_witness as FW, ni_compact_slice as NCS
    from benchmarks.prover.bench_c1_full_model_rtx6000d import (
        greedy_generate_tokens, load_r32_hf_model, make_statement_and_st_words, split_natural_outcome,
    )

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    B_gpu = FG.GpuBackend()
    tok = AutoTokenizer.from_pretrained(a.model)
    sys_toks = [int(x) for x in tok.encode("You are a helpful, accurate AI assistant.", add_special_tokens=False)[:24]]
    from prover.fpn_prover.runtime import profile as PROFILE
    menv = PROFILE.public_menv()            # ONE public profile (unified circuit); --k-tile is ignored
    sys_toks = sys_toks[:16]
    t0 = time.perf_counter()
    mc = FMC.MoEModelCommitment.build_from_safetensors(
        a.model, menv, max_layers=64, think_end_id=151668, max_rope_pos=512, sys_tokens=sys_toks, tool_end_id=151658, priv_max_cot=128, B=B_gpu,
    )
    print(f"[prep] model commitment {time.perf_counter() - t0:.1f}s", flush=True)
    env = PROFILE.public_env() if a.env == "public" else make_env(mc.menv, unified=a.unified)
    model = load_r32_hf_model(a.model, "cuda")
    dfa_none = P2M.Poseidon2Tree.build(np.zeros((1, 4), dtype=np.uint64), depth=env.dfa_tree_depth, B=B_gpu)
    reqs = []
    for i in range(a.n):
        utoks = [int(x) for x in tok.encode(f"Query {i}: What is {2 + i} + {3 + i}? Answer briefly.",
                                            add_special_tokens=False)[:16]]
        p_ids = list(mc.sys_tokens) + utoks
        g_raw = greedy_generate_tokens(model, p_ids, n_new=6, stop_id=mc.geom.eos_id)
        cot_i, vis_i, stop_i, fin_i, max_i, _ = split_natural_outcome(
            g_raw, n_cot=0, eos_id=mc.geom.eos_id, tool_end_id=mc.geom.tool_end_id)
        tc_i = FW.record_hf_causal_lm_trace(model, env, mc, prompt_ids=p_ids, gen_tokens=cot_i + vis_i + stop_i, B=B_gpu)
        stmt_pre, nst_i = make_statement_and_st_words(
            env, mc, tc_i, (0, 0, 0, 0), req_tokens=utoks, cot_tokens=cot_i, vis_tokens=vis_i,
            stop_tokens=stop_i, finish_reason=fin_i, max_tokens=max_i, dfa_active=0, B=B_gpu,
        )
        stmt_ni = NCS.to_ni_statement(stmt_pre) if a.ni else stmt_pre
        wit_i = FW.extract_welded_witness(env, stmt_ni, mc, tc_i, dfa_none, cot_tokens=cot_i, stop_tokens=stop_i,
                                          next_st_words=nst_i, B=B_gpu)
        del tc_i
        reqs.append((stmt_ni, wit_i))
        print(f"[prep] request {i} recorded", flush=True)
    del model
    gc.collect()
    torch.cuda.empty_cache()
    blob = pickle.dumps({"env": env, "reqs": reqs}, protocol=5)
    (out / "reqs.pkl").write_bytes(blob)
    print(f"[prep] wrote {len(blob) / 2**20:.1f} MiB to {out / 'reqs.pkl'}", flush=True)


class StageTimer:
    """Accumulate wall time per named stage by wrapping module functions (thread-agnostic)."""

    def __init__(self):
        self.acc: dict[str, list] = {}
        self._lock = threading.Lock()

    def wrap(self, mod, name, label=None):
        fn = getattr(mod, name)
        label = label or f"{mod.__name__.rsplit('.', 1)[-1]}.{name}"
        acc = self.acc.setdefault(label, [0.0, 0, 0.0])

        def w(*args, **kw):
            t0 = time.perf_counter()
            c0 = time.thread_time()
            try:
                return fn(*args, **kw)
            finally:
                dt = time.perf_counter() - t0
                dc = time.thread_time() - c0
                with self._lock:
                    acc[0] += dt
                    acc[1] += 1
                    acc[2] += dc
        w.__wrapped__ = fn
        setattr(mod, name, w)

    def report(self):
        return {k: {"s": round(v[0], 3), "calls": v[1], "thread_cpu_s": round(v[2], 3)} for k, v in sorted(self.acc.items(), key=lambda kv: -kv[1][0])}


def install_stage_timers(st: StageTimer):
    from prover.fpn_prover.backend import folded_engine as FE, multi_pcs as MP, relation2 as R2
    from prover.fpn_prover.circuit import dsl as Z, llm_v3 as LV3
    st.wrap(LV3, "_compile_llm_v3_circuit_only", "compile_circuit(witness-fill)")
    st.wrap(R2, "prove_relation2_multiphase", "prove_relation2_multiphase(total)")
    for name in ("_commit_packed_group", "_build_gkr_leaves_direct", "_prove_gkr_on_packed_leaves",
                 "_sumcheck_prove_fpn2", "pack_phase_adaptive", "plan_unified_gkr_batches", "choose_group_nbits",
                 "_eval_vec_claim_prover", "_claim_weight_table"):
        if hasattr(FE, name):
            st.wrap(FE, name)
    for name in ("prove_multi_open", "sample_gkr_masks") if False else ("prove_multi_open",):
        st.wrap(MP, name)
    for name in ("_materialize", "_claim_values", "_claim_value_prover", "_logup_mult", "_instance_terms",
                 "_degree"):
        if hasattr(Z, name):
            st.wrap(Z, name)
    from prover.fpn_prover.backend import multi_gkr as MG
    st.wrap(MG, "sample_gkr_masks")


def cmd_profile(a):
    import numpy as np  # noqa: F401
    import torch
    from prover.fpn_prover.backend import batch_prover as BP, cuda_engine as CE
    from prover.fpn_prover.circuit import llm_v3 as LV3

    if a.blocking_sync:
        import ctypes
        _cu = ctypes.CDLL("libcuda.so.1")      # CU_CTX_SCHED_BLOCKING_SYNC on the primary context, before it exists
        _cu.cuInit(0)
        _rc = _cu.cuDevicePrimaryCtxSetFlags_v2(0, 4)
        print(f"[profile] blocking-sync primary context flags rc={_rc}", flush=True)
    if a.async_pool:
        import cupy as _cp
        _cp.cuda.set_allocator(_cp.cuda.MemoryAsyncPool().malloc)
    data = pickle.loads((Path(a.data) / "reqs.pkl").read_bytes())
    env, reqs = data["env"], data["reqs"]
    if a.lanes > 1:
        return cmd_profile_lanes(a, env, reqs)
    eng = CE.CudaEngine()
    t0 = time.perf_counter()
    bp = BP.BatchProver(env, engine=eng, queries=128, max_batch=a.B, compile_workers=a.compile_workers)
    t_setup = time.perf_counter() - t0
    print(f"[profile] BatchProver setup (static descriptor compile) {t_setup:.2f}s", flush=True)
    if a.warm:
        _ = bp.prove_batch(reqs[:1])   # warmup / JIT
    eng.cp.get_default_memory_pool().free_all_blocks()
    torch.cuda.synchronize()

    st = StageTimer()
    install_stage_timers(st)
    events = []
    if a.timeline:
        orig_call = CE.KernelRendezvous.call

        def traced_call(self, op, key, payload):
            t0 = time.perf_counter()
            try:
                return orig_call(self, op, key, payload)
            finally:
                events.append((op, t0, time.perf_counter()))
        CE.KernelRendezvous.call = traced_call
    oplog = []
    if a.log_ops:
        for op in list(CE._EXECUTORS):
            fn0 = CE._EXECUTORS[op]

            def wrapped(engine, payloads, _fn=fn0, _op=op):
                eng.cp.cuda.Device().synchronize()
                t0 = time.perf_counter()
                r = _fn(engine, payloads)
                eng.cp.cuda.Device().synchronize()
                p0 = payloads[0]
                shp = getattr(p0[0] if isinstance(p0, tuple) else p0, "shape", None)
                pool = eng.cp.get_default_memory_pool()
                oplog.append((_op, len(payloads), str(shp)[:40], round((time.perf_counter() - t0) * 1000, 1),
                              round(pool.used_bytes() / 2**30, 2), round(pool.total_bytes() / 2**30, 2)))
                return r
            CE._EXECUTORS[op] = wrapped
    sub = reqs[:a.B] if a.B <= len(reqs) else (reqs * (a.B // len(reqs) + 1))[:a.B]
    prof = cProfile.Profile() if a.cprofile else None
    thread_profs = []
    if a.thread_profile:
        orig_one = bp._prove_one

        def prof_one(stmt, wit, *rest):
            pr = cProfile.Profile()
            thread_profs.append(pr)
            pr.enable()
            try:
                return orig_one(stmt, wit, *rest)
            finally:
                pr.disable()
        bp._prove_one = prof_one
    mon = _MemMonitor()
    c0 = _cpu_s()
    tc0 = _tree_cpu_s()
    t0 = t_start = time.perf_counter()
    if prof:
        prof.enable()
    try:
        arts = bp.prove_batch(sub)
    except BaseException:
        print("OPLOG_FAIL:" + json.dumps(oplog), flush=True)
        raise
    torch.cuda.synchronize()
    if prof:
        prof.disable()
    t_end = time.perf_counter()
    wall = t_end - t0
    cpu = _cpu_s() - c0
    tree_cpu = _tree_cpu_s() - tc0
    mon.stop()
    kern = bp.last_stats
    gpu_s = sum(float(v.get("wall_s", 0.0)) for v in kern.values())
    rep = {
        "B": a.B, "wall_s": round(wall, 3), "per_req_s": round(wall / a.B, 3), "cpu_core_s": round(cpu, 3),
        "gpu_kernel_s": round(gpu_s, 3), "stages": st.report(), "kernel_stats": kern,
        "rss_hwm_gib": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20, 3),
        "rss_children_hwm_gib": round(resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss / 2**20, 3),
        "compile_stats": getattr(bp, "last_compile_stats", {}),
        "tree_cpu_core_s": round(tree_cpu, 3), "peak_tree_rss_gib": mon.peak_rss_gib,
        "peak_vram_used_gib": mon.peak_vram_gib,
        "max_observed_kernel_batch_width": max((v["max_width"] for v in kern.values()), default=1),
        "lanes": 1, "lane_width": a.B,
    }
    if a.verify:
        ind_desc, ind_root = _independent_root(env)
        if (ind_desc, ind_root) != (bp.expected_desc, bp.expected_circuit_root):
            raise RuntimeError("prover descriptor != independently compiled descriptor")
        rep["circuit_root"] = ind_root.hex()
        rep.update(full_verify(arts, sub, ind_desc, ind_root, wasm_n=a.wasm_n))
    if oplog:
        rep["oplog"] = oplog
    if events:
        # Cluster calls released by the same executor pass; the gap between the previous pass end and the last
        # arrival is host work that the lock-step requests performed before this op (serialized under the GIL).
        events.sort(key=lambda e: e[2])
        clusters = []
        for op, t0, t1 in events:
            if clusters and clusters[-1]["op"] == op and abs(t1 - clusters[-1]["end"]) < 0.02:
                c = clusters[-1]
                c["first"], c["last"], c["end"] = min(c["first"], t0), max(c["last"], t0), max(c["end"], t1)
            else:
                clusters.append({"op": op, "first": t0, "last": t0, "end": t1})
        clusters.sort(key=lambda c: c["end"])
        gaps, prev = {}, t_start
        for c in clusters:
            g = gaps.setdefault(c["op"], [0, 0.0, 0.0])
            g[0] += 1
            g[1] += max(0.0, c["last"] - prev)
            g[2] += c["end"] - c["last"]
            prev = c["end"]
        rep["host_gap_before_op_s"] = {k: {"n": v[0], "host_gap_s": round(v[1], 3), "exec_s": round(v[2], 3)}
                                       for k, v in sorted(gaps.items(), key=lambda kv: -kv[1][1])}
        rep["host_gap_tail_s"] = round(t_end - prev, 3)
    print("PROFILE_JSON:" + json.dumps(rep), flush=True)
    if thread_profs:
        s = io.StringIO()
        ps = pstats.Stats(thread_profs[0], stream=s)
        for pr in thread_profs[1:]:
            ps.add(pr)
        ps.sort_stats("tottime").print_stats(45)
        ps.sort_stats("cumulative").print_stats(60)
        print(s.getvalue())
        if a.pstats_out:
            ps.dump_stats(a.pstats_out)
    if prof:
        s = io.StringIO()
        ps = pstats.Stats(prof, stream=s).sort_stats("cumulative")
        ps.print_stats(70)
        ps.sort_stats("tottime").print_stats(50)
        print(s.getvalue())
        if a.pstats_out:
            prof.dump_stats(a.pstats_out)


def cmd_profile_lanes(a, env, reqs):
    """B requests as `lanes` lock-step lanes (separate processes over a private MPS server)."""
    from prover.fpn_prover.backend import batch_lanes as BL
    from prover.fpn_prover.circuit import llm_v3 as LV3
    width = -(-a.B // a.lanes)
    sub = reqs[:a.B] if a.B <= len(reqs) else (reqs * (a.B // len(reqs) + 1))[:a.B]
    t0 = time.perf_counter()
    pool = BL.LanePool(env, lanes=a.lanes, lane_width=width, compile_workers=a.compile_workers,
                       mps_root=a.mps_root or None)
    print(f"[profile] lane pool ready in {time.perf_counter() - t0:.1f}s (mps={pool.mps is not None})", flush=True)
    try:
        pool.prove_batch(sub[:a.lanes])            # warmup: one request per lane
        mon = _MemMonitor()
        c0 = _tree_cpu_s()
        t0 = time.perf_counter()
        arts = pool.prove_batch(sub)
        wall = time.perf_counter() - t0
        cpu = _tree_cpu_s() - c0
        mon.stop()
        rep = {"B": a.B, "lanes": a.lanes, "lane_width": width, "mps": pool.mps is not None,
               "wall_s": round(wall, 3), "per_req_s": round(wall / a.B, 3), "tree_cpu_core_s": round(cpu, 3),
               "gpu_kernel_s": round(sum(float(v.get("wall_s", 0.0)) for st in pool.last_lane_stats
                                         for v in st["kernel_stats"].values()), 3),
               "kernel_stats": _merge_kernel_stats([st["kernel_stats"] for st in pool.last_lane_stats]),
               "lane_wall_s": [round(st["wall_s"], 3) for st in pool.last_lane_stats],
               "lane_compile": [st["compile_stats"] for st in pool.last_lane_stats],
               "peak_tree_rss_gib": mon.peak_rss_gib, "peak_vram_used_gib": mon.peak_vram_gib}
        rep["max_observed_kernel_batch_width"] = max((v["max_width"] for v in rep["kernel_stats"].values()), default=1)
        if a.verify:
            ind_desc, ind_root = _independent_root(env)
            if (ind_desc, ind_root) != (pool.expected_desc, pool.expected_circuit_root):
                raise RuntimeError("lane descriptor != independently compiled descriptor")
            rep["circuit_root"] = ind_root.hex()
            rep.update(full_verify(arts, sub, ind_desc, ind_root, wasm_n=a.wasm_n))
        print("PROFILE_JSON:" + json.dumps(rep), flush=True)
    finally:
        pool.close()


def _merge_kernel_stats(stats_list):
    out = {}
    for st in stats_list:
        for op, v in st.items():
            acc = out.setdefault(op, {"calls": 0, "launches": 0, "max_width": 0, "wall_s": 0.0})
            acc["calls"] += v["calls"]
            acc["launches"] += v["launches"]
            acc["max_width"] = max(acc["max_width"], v["max_width"])
            acc["wall_s"] = round(acc["wall_s"] + float(v.get("wall_s", 0.0)), 4)
    return out


class _MemMonitor:
    """Sample the whole process tree's memory (sum of PSS over parent + lanes + compile workers) and device memory."""

    def __init__(self, period=0.5):
        import psutil
        self.peak_rss_gib = 0.0
        self.peak_vram_gib = 0.0
        self._stop = threading.Event()
        self._me = psutil.Process()

        def run():
            import subprocess as sp
            while not self._stop.wait(period):
                try:
                    # PSS (proportional set size): copy-on-write pages shared with forked workers count once.
                    procs = [self._me] + self._me.children(recursive=True)
                    rss = 0
                    for p in procs:
                        try:
                            rss += p.memory_full_info().pss
                        except Exception:  # noqa: BLE001  (process exited between listing and sampling)
                            pass
                    self.peak_rss_gib = max(self.peak_rss_gib, round(rss / 2**30, 3))
                    out = sp.run(["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True, timeout=5).stdout.strip().splitlines()
                    if out:
                        self.peak_vram_gib = max(self.peak_vram_gib, round(float(out[0]) / 1024, 3))
                except Exception:  # noqa: BLE001
                    pass
        self._t = threading.Thread(target=run, daemon=True)
        self._t.start()

    def stop(self):
        self._stop.set()
        self._t.join()


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("prep")
    p.add_argument("--model", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--n", type=int, default=16)
    p.add_argument("--k-tile", type=int, default=2048)
    p.add_argument("--unified", action="store_true")
    p.add_argument("--env", choices=("public", "c4dev"), default="c4dev")
    p.add_argument("--ni", type=int, default=1)
    p = sp.add_parser("profile")
    p.add_argument("--data", required=True)
    p.add_argument("--B", type=int, default=1)
    p.add_argument("--cprofile", action="store_true")
    p.add_argument("--verify", action="store_true")
    p.add_argument("--pstats-out", default=None)
    p.add_argument("--unified", type=int, default=None)
    p.add_argument("--log-ops", action="store_true")
    p.add_argument("--warm", type=int, default=1)
    p.add_argument("--thread-profile", action="store_true")
    p.add_argument("--blocking-sync", action="store_true")
    p.add_argument("--compile-workers", type=int, default=16)
    p.add_argument("--timeline", action="store_true")
    p.add_argument("--async-pool", action="store_true")
    p.add_argument("--lanes", type=int, default=1)
    p.add_argument("--wasm-n", type=int, default=0)
    p.add_argument("--mps-root", default=os.environ.get("FPN_MPS_ROOT", "/tmp/fpn-mps"))
    a = ap.parse_args()
    {"prep": cmd_prep, "profile": cmd_profile}[a.cmd](a)


if __name__ == "__main__":
    main()
