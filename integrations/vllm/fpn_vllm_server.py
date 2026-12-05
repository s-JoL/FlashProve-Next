#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Production OpenAI / Anthropic-Compatible HTTP Server on Stock `vLLM 0.33` + `fpn_serve` CUDA-Graph Capture (`v3.0`).

Zero `enforce_eager` Python forward hooks, and strict ZK privacy:
  * Uses `serve/fpn_serve/engines/vllm/capture_plugin.py` (`load_format="fpn_capture"`,
    `CaptureTier.FULL_NO_KV`, `enforce_eager=False` -> `FULL_AND_PIECEWISE` CUDA Graphs,
    `enable_prefix_caching=True`, continuous batching, native `vLLM` GPU sampler, R32 `bf16`).
  * True Two-Phase Post-Commitment Challenge Flow:
      - Phase 1 (`POST /v1/chat/completions`): rejects pre-supplied `c_ext`, settles `PageStore`,
        builds salted 4-quadrant `trace_root` (`FullTraceCommitment`) and salted `St_new`, and returns
        a `<= 1 KiB` `fpn_receipt` (`c_pre`) + constant-size `8,192 B` AEAD `state_blob`.
      - Phase 2 (`POST /v1/proofs/{proof_id}/challenge`): accepts a one-shot client-drawn `c_ext`
        pinned to `c_pre` and queues the job to `Spool` for `prover_daemon.py`.
  * Strict Zero-Knowledge Multi-Turn & Stop-Token Privacy:
      - Prior turns' history (incl. hidden `<think>` CoT) stays 100% private in witness (`hist_tokens`
        authenticated against `Public(St_prev)` via `p2st`), NEVER echoed in `fpn_req_tokens` or `pub.bin`.
      - Terminal `eos_id` / `tool_end_id` is stripped into private `stop_tokens` (0 stop token IDs in
        `vis_tokens`, HTTP `token_ids`, or `pub.bin`).
      - Truncated `length` finishes under strict JSON Schema are refused (`provable=False`) so a partial
        prefix is NEVER certified as schema-valid.
"""
from __future__ import annotations

import argparse
import base64
import codecs
from collections import OrderedDict
import concurrent.futures
import hashlib
import json
import os
import pickle
import queue
import secrets
import sys
import threading
import time
from concurrent.futures import Future
from pathlib import Path

os.environ.setdefault("VLLM_ENABLE_V1_MULTIPROCESSING", "0")
os.environ.setdefault("VLLM_USE_FLASHINFER_SAMPLER", "0")

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent.parent
for p in (HERE, ROOT, ROOT / "prover", ROOT / "serve", ROOT / "verifier" / "python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from fpn_serve.engines.vllm import capture_plugin as CP  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402
from prover.fpn_prover.runtime import json_dfa as JD  # noqa: E402
from prover.fpn_prover.runtime import ni_compact_slice as NCS  # noqa: E402
from prover.fpn_prover.runtime import pagestore_bridge as PSB  # noqa: E402
from prover.fpn_prover.runtime import profile as PROFILE  # noqa: E402
from prover.fpn_prover.runtime import state_seal as SS  # noqa: E402
from prover.fpn_prover.runtime import streaming_witness as SW  # noqa: E402
from prover.fpn_prover.runtime import unified_weights as UW  # noqa: E402
from spool import Spool  # noqa: E402

THINK_END_ID = 151668    # Qwen3 `</think>`
TOOL_END_ID = 151658     # Qwen3 `</tool_call>`


def _first_eos_id(raw_eos) -> int:
    if isinstance(raw_eos, (list, tuple)):
        return int(raw_eos[0])
    return int(raw_eos)


class ServerShuttingDownError(RuntimeError):
    """Raised when a generation request finishes or arrives after graceful shutdown begins."""


def render_public_tools_header(tools: list, tool_choice=None) -> str:
    """Deterministic public tool-declaration block shared identically by server and zero-trust client."""
    canon_tools = json.dumps(tools, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    tc_str = "" if tool_choice is None else f"\ntool_choice={json.dumps(tool_choice, sort_keys=True, separators=(',', ':'), ensure_ascii=False)}"
    return (
        "<|im_start|>user\n"
        "Available tools (emit `<tool_call>{\"name\":...,\"arguments\":...}</tool_call>` when invoking a tool):\n"
        f"{canon_tools}{tc_str}<|im_end|>\n"
    )


def render_public_chat_text(body: dict) -> tuple[str, bool]:
    """Deterministic public prompt rendering shared by server and client verifier."""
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
    if thinking:
        parts.append("<think>\n")
    else:
        parts.append("<think>\n\n</think>\n\n")
    return "".join(parts), thinking


def extract_strict_json_schema(body: dict) -> dict | None:
    pol = JD.extract_strict_policy_from_request(body)
    return None if pol is None else pol[0]


class EngineLoop:
    """Dedicated background thread stepping `vLLM`'s `LLMEngine` (continuous batching across concurrent HTTP clients)."""

    def __init__(self, eng, sess, max_num_seqs: int = 8):
        self.eng = eng
        self.sess = sess
        self.max_num_seqs = max(1, int(max_num_seqs))
        self.inbox: queue.Queue = queue.Queue()
        self.active: dict[str, tuple] = {}
        self.steps = 0
        self.max_running = 0
        self._pg_lock = threading.Lock()
        self.pending_post_gen = 0
        self._settled_cv = threading.Condition()
        prev_cb = sess.sink.on_settled

        def _on_settled(rid: str) -> None:
            if prev_cb is not None:
                prev_cb(rid)
            with self._settled_cv:
                self._settled_cv.notify_all()

        sess.sink.on_settled = _on_settled
        self.thread = threading.Thread(target=self._loop, name="fpn-v3-engine-loop", daemon=True)

    def start(self):
        self.thread.start()

    def dec_post_gen(self) -> None:
        with self._pg_lock:
            if self.pending_post_gen > 0:
                self.pending_post_gen -= 1

    def run(self, prompt_ids: list[int], sp, on_out=None) -> tuple[str, object, list[int], object, int]:
        fut: Future = Future()
        self.inbox.put((list(prompt_ids), sp, on_out, fut))
        runner_rid, o, gen_ids = fut.result()
        try:
            deadline = time.monotonic() + 30.0
            while True:
                self.sess.sink.check()
                with self._settled_cv:
                    if runner_rid in self.sess.sink.finished or runner_rid in self.sess.sink.failed:
                        break
                    rem = deadline - time.monotonic()
                    if rem <= 0:
                        raise TimeoutError(f"DMA sink settle timed out for {runner_rid}")
                    self._settled_cv.wait(timeout=min(0.25, rem))
            if runner_rid in self.sess.sink.failed:
                raise RuntimeError(f"capture_failed: {self.sess.sink.failed[runner_rid]}")
            handle = self.sess.store.handle(runner_rid)
            if handle is None or handle.n_tokens == 0:
                raise RuntimeError("capture_handle_missing")
            handle.finish()
            mounted_pages = int(handle.mounted_prefix_pages)
            return runner_rid, o, gen_ids, handle, mounted_pages
        except BaseException:
            self.dec_post_gen()
            raise

    def _admit(self, item):
        from vllm.inputs import TokensPrompt

        prompt_ids, sp, on_out, fut = item
        rid = secrets.token_hex(12)
        tp = TokensPrompt(prompt_token_ids=prompt_ids)
        dedup_before = int(self.sess.store.stats.get("dedup_hits", 0))
        try:
            self.eng.add_request(rid, tp, sp)
        except Exception as e:
            fut.set_exception(e)
            return
        self.active[rid] = (prompt_ids, on_out, fut, dedup_before)

    def _loop(self):
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        with torch.inference_mode():
            self._loop_inner()

    def _loop_inner(self):
        while True:
            try:
                if not self.active:
                    self._admit(self.inbox.get())
                    admit_deadline = time.perf_counter() + 0.035
                    while len(self.active) < self.max_num_seqs:
                        rem = admit_deadline - time.perf_counter()
                        if rem <= 0:
                            break
                        try:
                            self._admit(self.inbox.get(timeout=rem))
                        except queue.Empty:
                            break
                while True:
                    try:
                        self._admit(self.inbox.get_nowait())
                    except queue.Empty:
                        break
                if not self.active:
                    continue
                self.max_running = max(self.max_running, len(self.active))
                outs = self.eng.step()
                self.steps += 1
            except Exception as e:
                for rid, (_pids, _, fut, _db) in list(self.active.items()):
                    if not fut.done():
                        fut.set_exception(RuntimeError(f"vLLM step failed: {e}"))
                    try:
                        self.eng.abort_request([rid])
                    except Exception:
                        pass
                self.active.clear()
                continue

            finished_batch = []
            open_now = None
            for o in outs:
                base_rid = o.request_id if o.request_id in self.active else o.request_id.rsplit("-", 1)[0]
                ent = self.active.get(base_rid)
                if ent is None:
                    continue
                pids, on_out, fut, dedup_before = ent
                if on_out is not None:
                    try:
                        on_out(o)
                    except Exception:
                        pass
                if o.finished:
                    del self.active[base_rid]
                    if open_now is None:
                        open_now = list(self.sess.store.open_ids())
                    gen_ids = [int(x) for x in o.outputs[0].token_ids]
                    cand_ids = [cid for cid in open_now if cid == base_rid or cid.rsplit("-", 1)[0] == base_rid]
                    runner_rid = cand_ids[0] if cand_ids else f"{base_rid}-0"
                    finished_batch.append((runner_rid, o, gen_ids, fut))

            if finished_batch:
                try:
                    self.sess.finish_requests([it[0] for it in finished_batch])
                except Exception as exc_fl:
                    for _rr, _o, _gids, fut in finished_batch:
                        if not fut.done():
                            fut.set_exception(exc_fl)
                    continue
                with self._pg_lock:
                    self.pending_post_gen += len(finished_batch)
                for runner_rid, o, gen_ids, fut in finished_batch:
                    fut.set_result((runner_rid, o, gen_ids))


PUBLIC_COT_ENVELOPE = 128


def _fsync_dir_path(dpath: Path) -> None:
    dfd = os.open(str(dpath), os.O_RDONLY)
    try:
        os.fsync(dfd)
    finally:
        os.close(dfd)


def _mkdir_0700(dpath: Path) -> None:
    dpath.mkdir(parents=True, exist_ok=True, mode=0o700)
    os.chmod(dpath, 0o700)


def _atomic_pickle_0600(dst: Path, obj, *, fsync_file: bool = True, fsync_parent: bool = True) -> None:
    tmp = dst.parent / f".{dst.name}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
        pickle.dump(obj, f, protocol=pickle.HIGHEST_PROTOCOL)
        f.flush()
        if fsync_file:
            os.fsync(f.fileno())
    os.replace(tmp, dst)
    if fsync_parent:
        _fsync_dir_path(dst.parent)


def _atomic_write_0600(dst: Path, data: bytes, *, fsync_file: bool = True, fsync_parent: bool = True) -> None:
    tmp = dst.parent / f".{dst.name}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    os.fchmod(fd, 0o600)
    with os.fdopen(fd, "wb") as f:
        f.write(data)
        f.flush()
        if fsync_file:
            os.fsync(f.fileno())
    os.replace(tmp, dst)
    if fsync_parent:
        _fsync_dir_path(dst.parent)


def make_serving_model_header(mc: FMC.MoEModelCommitment) -> FMC.MoEModelCommitment:
    """Compact serving-only copy of the unified commitment (`MoEModelCommitment.serving_header`)."""
    return mc.serving_header()


class TraceCommitBatcher:
    """Dedicated micro-batching GPU trace-commitment worker shared by live HTTP handlers and throughput workers.
    Drains all concurrently ready requests (`1..8` at a time, zero artificial timer delay) into the ONE unified trace
    builder (`PSB.batch_unified_trace_roots`, root-only) under `trace_lock`."""

    def __init__(
        self,
        layout,
        env,
        model_com,
        proj,
        B_gpu,
        trace_lock: threading.Lock,
        max_batch: int = 8,
        coalesce_idle_s: float = 0.008,
        coalesce_busy_s: float = 0.160,
        engine_loop: EngineLoop | None = None,
    ):
        self.layout = layout
        self.env = env
        self.model_com = model_com
        self.proj = proj
        self.B_gpu = B_gpu
        self.trace_lock = trace_lock
        self.max_batch = max_batch
        self.coalesce_idle_s = coalesce_idle_s
        self.coalesce_busy_s = coalesce_busy_s
        self.engine_loop = engine_loop
        self.q: queue.Queue = queue.Queue()
        self.th = threading.Thread(target=self._loop, name="fpn-trace-commit-batcher", daemon=True)

    def start(self) -> None:
        self.th.start()

    def submit(
        self,
        handle,
        fwd_toks: list[int],
        n_prompt: int,
        gen_toks: list[int],
        salt_seed: bytes | None = None,
        *,
        st_meta: dict | None = None,
        u16_path: Path | None = None,
        from_engine_loop: bool = False,
    ):
        fut: Future = Future()
        self.q.put((handle, fwd_toks, int(n_prompt), list(gen_toks), salt_seed, st_meta, u16_path, fut))
        if from_engine_loop and self.engine_loop is not None:
            self.engine_loop.dec_post_gen()
        return fut.result()

    def _loop(self) -> None:
        if torch.cuda.is_available():
            torch.cuda.set_device(0)
        with torch.inference_mode():
            self._loop_inner()

    def _loop_inner(self) -> None:
        from prover.fpn_prover.circuit import poseidon2_merkle as P2M

        while True:
            first = self.q.get()
            if first is None:
                return
            batch = [first]
            t_first = time.perf_counter()
            idle_grace_deadline: float | None = None
            while len(batch) < self.max_batch:
                try:
                    while len(batch) < self.max_batch:
                        nxt_now = self.q.get_nowait()
                        if nxt_now is None:
                            self.q.put(None)
                            break
                        batch.append(nxt_now)
                    if len(batch) >= self.max_batch:
                        break
                except queue.Empty:
                    pass
                now = time.perf_counter()
                hard_rem = (t_first + self.coalesce_busy_s) - now
                if hard_rem <= 0:
                    break
                eng_busy = (
                    self.engine_loop is not None
                    and (
                        bool(self.engine_loop.active)
                        or not self.engine_loop.inbox.empty()
                        or self.engine_loop.sess.sink.pending > 0
                        or self.engine_loop.pending_post_gen > 0
                    )
                )
                if eng_busy:
                    idle_grace_deadline = None
                    wait_s = min(0.008, hard_rem)
                else:
                    if idle_grace_deadline is None:
                        idle_grace_deadline = now + self.coalesce_idle_s
                    wait_s = min(idle_grace_deadline - now, hard_rem)
                    if wait_s <= 0:
                        try:
                            nxt = self.q.get_nowait()
                            if nxt is None:
                                self.q.put(None)
                                break
                            batch.append(nxt)
                            continue
                        except queue.Empty:
                            break
                try:
                    nxt = self.q.get(timeout=wait_s)
                    if nxt is None:
                        self.q.put(None)
                        break
                    batch.append(nxt)
                except queue.Empty:
                    if not eng_busy and idle_grace_deadline is not None and time.perf_counter() >= idle_grace_deadline:
                        break
            try:
                b_items = [(it[0], it[1], it[2], it[3], it[4]) for it in batch]
                u16_paths = [it[6] for it in batch]
                st_indices = [idx for idx, it in enumerate(batch) if it[5] is not None]
                with self.trace_lock:
                    res_list = PSB.batch_unified_trace_roots(
                        b_items, self.layout, self.env, self.model_com, self.proj,
                        B=self.B_gpu, return_raw_u16=False, write_u16_paths=u16_paths,
                    )
                    st_out_map: dict[int, tuple[tuple[int, int, int, int], np.ndarray]] = {}
                    if st_indices:
                        st_words_list = []
                        for idx in st_indices:
                            r_fp4, _, _ = res_list[idx]
                            sm = batch[idx][5]
                            st_words_list.append(
                                FTC.encode_state_anchor_words(
                                    sm["st_prev_fp4"], self.model_com.model_id, r_fp4, sm["dfa_root"],
                                    req_horner_digest_fp2=sm["rd2"], vis_horner_digest_fp2=sm["vd2"],
                                    n_req=sm["n_req"], n_vis=sm["n_vis"],
                                    finish_reason=sm["finish_reason"], max_tokens=sm["max_tokens"],
                                    temperature_scaled=sm["temp_sc"], top_p_scaled=sm["topp_sc"],
                                    dfa_active=sm["dfa_active"], hist_blocks=self.env.hist_blocks,
                                    next_hist_tokens=sm["next_hist"],
                                )
                            )
                        st_digs = P2M.sponge_hash_batch(
                            np.stack(st_words_list, axis=0), domain=FTC.DOM_STATE_ANCHOR, B=self.B_gpu,
                        )
                        for k_pos, idx in enumerate(st_indices):
                            st_out_map[idx] = (tuple(int(x) for x in st_digs[k_pos]), st_words_list[k_pos])
                for idx, (it, (r_fp4, s_seed, _)) in enumerate(zip(batch, res_list)):
                    if idx in st_out_map:
                        st_fp4, st_w = st_out_map[idx]
                        it[7].set_result((r_fp4, s_seed, st_fp4, st_w))
                    else:
                        it[7].set_result((r_fp4, s_seed))
            except Exception as exc:
                for it in batch:
                    if not it[7].done():
                        it[7].set_exception(exc)


class FpnV3VLLMServer:
    def __init__(self, args):
        from transformers import AutoTokenizer
        from vllm import LLM

        torch.backends.cuda.matmul.allow_tf32 = False
        if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
            torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False

        self.args = args
        self.spool = Spool(args.spool)
        self.tok = AutoTokenizer.from_pretrained(args.model)
        self.hf_cfg = json.loads((Path(args.model) / "config.json").read_text())
        self.V = int(self.hf_cfg["vocab_size"])
        self.eos_id = _first_eos_id(self.hf_cfg.get("eos_token_id"))
        self.tool_end_id = int(args.tool_end_id)
        self.priv_max_cot = int(args.priv_max_cot)
        if self.priv_max_cot > PUBLIC_COT_ENVELOPE:
            raise ValueError(f"priv_max_cot={self.priv_max_cot} exceeds PUBLIC_COT_ENVELOPE={PUBLIC_COT_ENVELOPE}")
        self.token_bytes = JD.token_bytes_from_hf_tokenizer(self.tok)

        store_dir = Path(args.store)
        self.store_dir = store_dir
        _mkdir_0700(store_dir)
        srv_cfg_path = store_dir / "serving_v3.json"
        mc_pkl_path = store_dir / "model_commitment_v3.pkl"
        mc_hdr_path = store_dir / "serving_model_header_v3.pkl"

        self.B_gpu = None
        if torch.cuda.is_available():
            from prover.fpn_prover.backend import field_gpu as FG

            self.B_gpu = FG.GpuBackend()
        self.release_channel = str(getattr(args, "release_channel", "fpn-verified-v3") or "fpn-verified-v3")
        self._shutting_down = False
        # ONE public profile -> ONE static circuit_root for every family (never an ad-hoc envelope)
        self.env = PROFILE.public_env()
        self.menv = self.env.menv
        if int(args.max_model_len) > self.env.t_pad:
            raise ValueError(f"max_model_len={args.max_model_len} exceeds the public profile t_pad={self.env.t_pad}")

        for _priv_p in (
            mc_pkl_path,
            mc_hdr_path,
            srv_cfg_path,
            self.store_dir / "operator_reconciliation.json",
        ):
            if _priv_p.exists():
                os.chmod(_priv_p, 0o600)

        if (mc_hdr_path.exists() or mc_pkl_path.exists()) and srv_cfg_path.exists():
            if mc_hdr_path.exists():
                with open(mc_hdr_path, "rb") as f:
                    self.model_com = pickle.load(f)
            else:
                import gc
                with open(mc_pkl_path, "rb") as f:
                    full_mc: FMC.MoEModelCommitment = pickle.load(f)
                self.model_com = make_serving_model_header(full_mc)
                _atomic_pickle_0600(mc_hdr_path, self.model_com)
                del full_mc
                gc.collect()
            srv_meta = json.loads(srv_cfg_path.read_text())
            self.wrap_key = bytes.fromhex(srv_meta["wrap_key_hex"])
            self.sys_tokens = [int(x) for x in srv_meta["sys_tokens"]]
        else:
            import gc
            sys_txt = args.system_prompt or "You are a helpful, accurate AI assistant."
            self.sys_tokens = [int(x) for x in self.tok.encode(sys_txt, add_special_tokens=False)[:24]]
            self.wrap_key = secrets.token_bytes(32)
            print(f"[server-v3] Building the 100% unified MoEModelCommitment for {args.model}...", flush=True)
            think_id = self.tok.convert_tokens_to_ids("</think>")
            full_mc = FMC.MoEModelCommitment.build_from_safetensors(
                args.model, self.menv, max_layers=self.env.max_layers, max_rope_pos=self.env.t_pad,
                sys_tokens=self.sys_tokens, tool_end_id=self.tool_end_id,
                think_end_id=(int(think_id) if isinstance(think_id, int) and think_id >= 0 else None),
                priv_max_cot=self.priv_max_cot, B=self.B_gpu,
            )
            _atomic_pickle_0600(mc_pkl_path, full_mc)
            mmap_dir_init = store_dir / "model_commitment_mmap_v3"
            if not mmap_dir_init.exists():
                SW.MmapModelCommitmentStore.save_from_commitment(full_mc, mmap_dir_init)
            self.model_com = make_serving_model_header(full_mc)
            _atomic_pickle_0600(mc_hdr_path, self.model_com)
            del full_mc
            gc.collect()
            _atomic_write_0600(
                srv_cfg_path,
                (json.dumps({
                    "model_id_hex": self.model_com.model_id_bytes.hex(),
                    "wrap_key_hex": self.wrap_key.hex(),
                    "sys_tokens": self.sys_tokens,
                }, indent=2) + "\n").encode("utf-8"),
            )

        # Fail closed at startup if `trace_tree_depth` / `tok_bits` cannot hold the full public `t_pad` envelope!
        if self.env.t_pad >= (1 << self.env.tok_bits) - 64:
            raise ValueError(f"tok_bits={self.env.tok_bits} insufficient for t_pad={self.env.t_pad} + 64 ZK blinding rows")
        PSB.check_trace_region_capacities(self.env, self.model_com, n_exec=self.env.t_pad, n_gen_slots=self.env.t_pad)

        self.model_id_hex = self.model_com.model_id_bytes.hex()
        self.default_challenge_mode = str(getattr(args, "default_challenge_mode", "post_commit") or "post_commit")
        self._ni_mc_lock = threading.Lock()
        self._ni_full_mc = None
        self.default_dfa_root = (0, 0, 0, 0)
        self._schema_cache: OrderedDict[str, tuple] = OrderedDict()
        self._schema_cache_max = 64
        self._schema_cache_lock = threading.Lock()
        self._trace_lock = threading.Lock()
        self._chal_lock = threading.Lock()
        self._metrics_lock = threading.Lock()
        self._operator_metrics_path = store_dir / "operator_metrics.jsonl"
        m_fd = os.open(str(self._operator_metrics_path), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o600)
        os.fchmod(m_fd, 0o600)
        self._metrics_fp = os.fdopen(m_fd, "a", encoding="utf-8", buffering=1)
        self._awaiting_dir = Path(args.spool) / "awaiting_challenge"
        self._challenged_dir = Path(args.spool) / "challenged"
        _mkdir_0700(self._awaiting_dir)
        _mkdir_0700(self._challenged_dir)
        self.awaiting_ttl_s = float(getattr(args, "awaiting_ttl_s", 600.0))
        self.max_awaiting = max(8, int(getattr(args, "max_awaiting", 24)))
        self._challenged_ids: set[str] = {p.stem for p in self._challenged_dir.glob("*.done")}
        self._awaiting_challenge: dict[str, dict] = {}
        self._in_ram_rids: set[str] = set()
        self._reconcile_awaiting_on_startup()

        ps_mib = int(getattr(args, "page_store_mib", 0) or 0)
        if ps_mib <= 0:
            try:
                tot_ram_bytes = os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES")
            except (AttributeError, ValueError, OSError):
                tot_ram_bytes = 32 << 30
            for _cg_p in ("/sys/fs/cgroup/memory.max", "/sys/fs/cgroup/memory/memory.limit_in_bytes"):
                try:
                    raw_cg = Path(_cg_p).read_text().strip()
                    if raw_cg.isdigit():
                        cg_b = int(raw_cg)
                        if 0 < cg_b < (1 << 50):
                            tot_ram_bytes = min(tot_ram_bytes, cg_b)
                except OSError:
                    pass
            tot_ram_mib = tot_ram_bytes >> 20
            ps_mib = min(12288, tot_ram_mib // 8)
            if ps_mib < 64:
                raise ValueError(f"insufficient host/cgroup memory ({tot_ram_mib} MiB) for automatic PageStore sizing")

        cap_cfg = CP.CaptureConfig(
            tier=CP.CaptureTier.FULL_NO_KV,
            capture_norm_outputs=False,
            capture_act=True,
            ring_mib=int(args.ring_mib),
            max_batched_tokens=int(args.max_batched_tokens),
            page_store_mib=ps_mib,
            copy_workers=8,
            enforce_tier_ring_cap=False,
        )
        CP.configure_capture(cap_cfg)

        llm_extra = {}
        if not args.enforce_eager:
            llm_extra["compilation_config"] = {
                "mode": 3, "backend": "eager", "custom_ops": ["all"], "cudagraph_mode": "FULL_AND_PIECEWISE",
            }

        t0 = time.perf_counter()
        self.llm = LLM(
            model=args.model,
            load_format="fpn_capture",
            enforce_eager=bool(args.enforce_eager),
            dtype="bfloat16",
            gpu_memory_utilization=float(args.gpu_memory_utilization),
            max_model_len=int(args.max_model_len),
            block_size=16,
            enable_prefix_caching=True,
            max_num_seqs=int(args.max_num_seqs),
            max_num_batched_tokens=int(args.max_batched_tokens),
            **llm_extra,
        )
        worker = self.llm.llm_engine.engine_core.engine_core.model_executor.driver_worker.worker
        self.runner_name = CP.install_runner(worker)
        self.sess = CP.get_session()
        try:
            # dense GQA families: ZERO-COPY views into vLLM's resident bf16 weights
            self.proj = UW.VllmResidentWeights.from_vllm_worker(worker)
        except Exception:
            # every other family: exact native checkpoint decode, streamed per layer under a bounded VRAM LRU
            self.proj = UW.NativeCheckpointWeights(args.model, device="cuda")
        self.load_s = round(time.perf_counter() - t0, 2)
        self.loop = EngineLoop(self.llm.llm_engine, self.sess, max_num_seqs=int(args.max_num_seqs))
        self.loop.start()
        self.commit_batcher = TraceCommitBatcher(
            self.sess.layout, self.env, self.model_com, self.proj, self.B_gpu, self._trace_lock,
            max_batch=max(2, int(getattr(args, "commit_max_batch", 0) or args.max_num_seqs)),
            coalesce_busy_s=float(getattr(args, "commit_coalesce_busy_s", 0.160)),
            engine_loop=self.loop,
        )
        self.commit_batcher.start()

        # Pre-warm `TraceCommitBatcher` GPU/CuPy memory pools up to full batch capacity on an isolated CPU
        # mock session (`self.sess` stays 100% untouched) so live HTTP bursts incur zero cold `cudaMalloc` stalls.
        if getattr(self.B_gpu, "name", "") == "cupy":
            half_q_cap = 1 << max(0, self.env.trace_tree_depth - 3)
            ql_per_tok = max(1, self.model_com.geom.n_layers * self.model_com.geom.n_q_heads)
            w_len = max(2, min(int(args.max_model_len), self.env.t_pad, half_q_cap // ql_per_tok))
            w_cfg = CP.CaptureConfig(
                tier=CP.CaptureTier.FULL_NO_KV, capture_norm_outputs=False, capture_act=True,
                ring_mib=max(512, int(args.ring_mib)), max_batched_tokens=max(w_len, 64),
                copy_workers=2, enforce_tier_ring_cap=False,
            )
            w_sess = CP.CaptureSession.create(self.sess.layout.dims, w_cfg, backend="cpu")
            try:
                w_m = max(2, int(args.max_num_seqs))
                w_toks = [1] * w_len
                w_bytes = bytes(w_len * w_sess.layout.stride_bytes)
                for wi in range(w_m):
                    wrid = f"pool-warm-{wi}"
                    w_sess.register_request(wrid)
                    w_sess.step_cpu([(wrid, w_toks)], w_bytes)
                    w_sess.sink.pump()
                w_sess.settle(30.0)
                w_np = min(16, w_len - 1)
                with concurrent.futures.ThreadPoolExecutor(max_workers=w_m) as w_pool:
                    list(
                        w_pool.map(
                            lambda wi: self.commit_batcher.submit(
                                w_sess.store.handle(f"pool-warm-{wi}"), w_toks, w_np, w_toks[w_np:],
                            ),
                            range(w_m),
                        )
                    )
                self.commit_batcher.submit(w_sess.store.handle("pool-warm-0"), w_toks, w_np, w_toks[w_np:])
            finally:
                w_sess.close()
        self._stop_sweeper = threading.Event()
        self._sweeper_thread = threading.Thread(
            target=self._run_awaiting_sweeper, name="fpn-v3-awaiting-sweeper", daemon=True,
        )
        self._sweeper_thread.start()
        print(
            f"[server-v3] READY in {self.load_s}s | channel={self.release_channel} | model_id={self.model_id_hex[:16]}.. "
            f"| cudagraph={not args.enforce_eager} | runner={self.runner_name}",
            flush=True,
        )

    def _run_awaiting_sweeper(self) -> None:
        while not self._stop_sweeper.wait(10.0):
            with self._chal_lock:
                if self._shutting_down:
                    break
                self._prune_awaiting_locked()

    def _release_runner_handle(self, runner_rid: str) -> None:
        """Unpin request handle while keeping 16-token full pages in `PageStore` for `enable_prefix_caching=True` hits!"""
        if not runner_rid:
            return
        self._in_ram_rids.discard(runner_rid)
        self.sess.store.close_request(runner_rid)
        self.sess._finish_queued.discard(runner_rid)
        self.sess.sink.finished.pop(runner_rid, None)
        self.sess.sink.failed.pop(runner_rid, None)
        self.sess.scheduled.pop(runner_rid, None)

    def flush_pending_spills(self) -> None:
        """Atomically seal `_shutting_down = True` under `_chal_lock` (preventing any late handler from
        registering or acknowledging a receipt after the snapshot) and persist ALL active awaiting
        captures (`<= max_awaiting`) together with their latest `last_access` timestamp to `.u16` + `.pkl`
        + `fsync`. Raises loudly if any capture read/write fails so an acknowledged receipt is NEVER
        silently deleted during shutdown."""
        self._stop_sweeper.set()
        now = time.time()
        with self._chal_lock:
            self._shutting_down = True
            # Expire ONLY confirmed TTL-elapsed entries; do NOT touch `.u16` before `_spill_one` collects I/O errors!
            ttl_expired = [
                pid for pid, rec in self._awaiting_challenge.items()
                if (now - float(rec.get("last_access", rec.get("created", 0.0)))) > self.awaiting_ttl_s
            ]
            for pid in ttl_expired:
                self._drop_awaiting_files_locked(pid)
            while len(self._awaiting_challenge) > self.max_awaiting:
                oldest_pid = min(
                    self._awaiting_challenge.keys(),
                    key=lambda k: float(
                        self._awaiting_challenge[k].get("last_access", self._awaiting_challenge[k].get("created", 0.0))
                    ),
                )
                self._drop_awaiting_files_locked(oldest_pid)
            items_to_spill = [
                (pid, dict(rec))
                for pid, rec in sorted(
                    self._awaiting_challenge.items(),
                    key=lambda kv: float(kv[1].get("last_access", kv[1].get("created", 0.0))),
                )
            ]
        spill_errors: list[tuple[str, BaseException]] = []
        err_lock = threading.Lock()

        def _persist_pkl_monotone(pid: str, snap_rec: dict) -> None:
            pkl_p = self._awaiting_dir / f"{pid}.pkl"
            with self._chal_lock:
                live_rec = self._awaiting_challenge.get(pid)
                merged = dict(snap_rec if live_rec is None else live_rec)
                merged["last_access"] = max(
                    float(snap_rec.get("last_access", snap_rec.get("created", 0.0))),
                    float(merged.get("last_access", merged.get("created", 0.0))),
                )
                if live_rec is not None:
                    live_rec["last_access"] = merged["last_access"]
                _atomic_pickle_0600(pkl_p, merged, fsync_file=True, fsync_parent=False)

        def _spill_one(pair: tuple[str, dict]) -> None:
            pid, rec = pair
            u16_p = self._awaiting_dir / f"{pid}.u16"
            runner_rid = str(rec.get("runner_rid", ""))
            try:
                h_sp = self.sess.store.handle(runner_rid) if runner_rid else None
                if h_sp is None:
                    if not PSB.validate_atomic_u16_header(u16_p):
                        raise RuntimeError(f"missing PageStore handle and .u16 for {pid}")
                    _persist_pkl_monotone(pid, rec)
                    return
                n_exec_cap = len(rec["forwarded_tokens"])
                unp_sp = PSB.unpack_pagestore_raw_u16(h_sp, self.sess.layout, rec["full_forwarded_tokens"], keep_numpy_copy=True)
                PSB.write_atomic_u16(u16_p, unp_sp.raw_u16_mat[:n_exec_cap], fsync_file=True)
                _persist_pkl_monotone(pid, rec)
            except BaseException as exc:
                with err_lock:
                    spill_errors.append((pid, exc))
                return
            with self._chal_lock:
                self._release_runner_handle(runner_rid)

        if items_to_spill:
            with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, len(items_to_spill))) as sp_pool:
                list(sp_pool.map(_spill_one, items_to_spill))
            _fsync_dir_path(self._awaiting_dir)
        if spill_errors:
            pid0, exc0 = spill_errors[0]
            raise RuntimeError(f"graceful shutdown spill failed for {len(spill_errors)} receipt(s), first={pid0}: {exc0}") from exc0

    def _drop_awaiting_files_locked(self, pid: str) -> None:
        rec = self._awaiting_challenge.pop(pid, None)
        if rec is not None and rec.get("runner_rid"):
            self._release_runner_handle(str(rec["runner_rid"]))
        (self._awaiting_dir / f"{pid}.pkl").unlink(missing_ok=True)
        (self._awaiting_dir / f"{pid}.u16").unlink(missing_ok=True)

    def _has_live_or_spilled_capture_locked(self, pid: str, rec: dict) -> bool:
        rrid = str(rec.get("runner_rid", ""))
        if rrid and self.sess.store.handle(rrid) is not None:
            return True
        return PSB.validate_atomic_u16_header(self._awaiting_dir / f"{pid}.u16")

    def _prune_awaiting_locked(self, now: float | None = None) -> None:
        if now is None:
            now = time.time()
        expired: list[str] = []
        for pid, rec in list(self._awaiting_challenge.items()):
            if (now - float(rec.get("last_access", rec.get("created", 0.0)))) > self.awaiting_ttl_s:
                expired.append(pid)
                continue
            try:
                has_cap = self._has_live_or_spilled_capture_locked(pid, rec)
            except OSError:
                # Preserve files on transient I/O errors rather than misclassifying as missing capture!
                continue
            if not has_cap:
                expired.append(pid)
        for pid in expired:
            self._drop_awaiting_files_locked(pid)
        while len(self._awaiting_challenge) > self.max_awaiting:
            oldest_pid = min(
                self._awaiting_challenge.keys(),
                key=lambda k: float(
                    self._awaiting_challenge[k].get("last_access", self._awaiting_challenge[k].get("created", 0.0))
                ),
            )
            self._drop_awaiting_files_locked(oldest_pid)

    def _reconcile_awaiting_on_startup(self) -> None:
        now = time.time()
        for tmp_p in self._awaiting_dir.glob(".*.tmp"):
            tmp_p.unlink(missing_ok=True)
        loaded: list[tuple[float, str, dict]] = []
        for pkl_p in self._awaiting_dir.glob("*.pkl"):
            pid = pkl_p.stem
            u16_p = self._awaiting_dir / f"{pid}.u16"
            if pid in self._challenged_ids or not PSB.validate_atomic_u16_header(u16_p):
                pkl_p.unlink(missing_ok=True)
                u16_p.unlink(missing_ok=True)
                continue
            os.chmod(pkl_p, 0o600)
            os.chmod(u16_p, 0o600)
            try:
                with open(pkl_p, "rb") as f_aw:
                    rec = pickle.load(f_aw)
                last_acc = float(rec.get("last_access", rec.get("created", 0.0)))
            except (pickle.UnpicklingError, EOFError, ValueError, KeyError, TypeError, AttributeError):
                pkl_p.unlink(missing_ok=True)
                u16_p.unlink(missing_ok=True)
                continue
            if (now - last_acc) > self.awaiting_ttl_s:
                pkl_p.unlink(missing_ok=True)
                u16_p.unlink(missing_ok=True)
                continue
            loaded.append((last_acc, pid, rec))
        for orphan_u16 in self._awaiting_dir.glob("*.u16"):
            if not (self._awaiting_dir / f"{orphan_u16.stem}.pkl").exists():
                orphan_u16.unlink(missing_ok=True)
        loaded.sort(key=lambda t: t[0])
        while len(loaded) > self.max_awaiting:
            _, drop_pid, _ = loaded.pop(0)
            (self._awaiting_dir / f"{drop_pid}.pkl").unlink(missing_ok=True)
            (self._awaiting_dir / f"{drop_pid}.u16").unlink(missing_ok=True)
        for _cr, pid, rec in loaded:
            self._awaiting_challenge[pid] = rec

    def _has_valid_awaiting_locked(self, pid: str) -> bool:
        now = time.time()
        self._prune_awaiting_locked(now)
        if pid in self._challenged_ids:
            return False
        pkl_p = self._awaiting_dir / f"{pid}.pkl"
        if pid in self._awaiting_challenge:
            rec = self._awaiting_challenge[pid]
            if not self._has_live_or_spilled_capture_locked(pid, rec):
                self._drop_awaiting_files_locked(pid)
                return False
            rec["last_access"] = now
            if not self._shutting_down:
                _atomic_pickle_0600(pkl_p, rec, fsync_file=False, fsync_parent=False)
            return True
        u16_p = self._awaiting_dir / f"{pid}.u16"
        if pkl_p.exists() and PSB.validate_atomic_u16_header(u16_p):
            try:
                with open(pkl_p, "rb") as f_aw:
                    rec = pickle.load(f_aw)
                last_acc = float(rec.get("last_access", rec.get("created", 0.0)))
            except (pickle.UnpicklingError, EOFError, ValueError, KeyError, TypeError, AttributeError):
                self._drop_awaiting_files_locked(pid)
                return False
            if (now - last_acc) <= self.awaiting_ttl_s:
                rec["last_access"] = now
                if not self._shutting_down:
                    _atomic_pickle_0600(pkl_p, rec, fsync_file=False, fsync_parent=False)
                self._awaiting_challenge[pid] = rec
                self._prune_awaiting_locked(now)
                return pid in self._awaiting_challenge
            self._drop_awaiting_files_locked(pid)
        return False

    def _get_or_compile_schema_dfa(
        self,
        schema_obj: dict,
        prefix_bytes: bytes = b"",
        suffix_bytes: bytes = b"",
    ) -> tuple[JD.SchemaDFA, tuple[int, int, int, int]]:
        q_cap = (1 << self.env.dfa_state_bits) - 1
        sdfa = JD.compile_json_schema_dfa(
            schema_obj, prefix_bytes=prefix_bytes, suffix_bytes=suffix_bytes, q_max=q_cap,
        )
        # Cache ONLY `(sdfa, 32B dfa_root)` keyed by the minimal co-accessible DFA's isomorphism digest
        # (Myhill-Nerode theorem: 0% language collision, `< 100 KiB` per entry, bounded LRU `<= 64`!).
        lang_key = (
            f"{sdfa.n_states}:"
            + hashlib.sha256(sdfa.trans.tobytes() + json.dumps(sorted(sdfa.accept)).encode("ascii")).hexdigest()
        )
        with self._schema_cache_lock:
            cached = self._schema_cache.get(lang_key)
            if cached is not None:
                self._schema_cache.move_to_end(lang_key)
                return sdfa, cached[1]
        with self._trace_lock:
            root_t = JD.build_schema_dfa_root_only(
                self.env, sdfa, self.token_bytes, B=self.B_gpu,
            )
        with self._schema_cache_lock:
            self._schema_cache[lang_key] = (sdfa, root_t)
            while len(self._schema_cache) > self._schema_cache_max:
                self._schema_cache.popitem(last=False)
        return sdfa, root_t

    def _get_ni_model_com(self):
        with self._ni_mc_lock:
            if self._ni_full_mc is not None:
                return self._ni_full_mc
            mmap_d = self.store_dir / "model_commitment_mmap_v3"
            mc_pkl = self.store_dir / "model_commitment_v3.pkl"
            if (mmap_d / "meta.json").exists():
                self._ni_full_mc = SW.MmapModelCommitmentStore.open_readonly(mmap_d)
            elif mc_pkl.exists():
                with open(mc_pkl, "rb") as f:
                    full_mc = pickle.load(f)
                SW.MmapModelCommitmentStore.save_from_commitment(full_mc, mmap_d)
                del full_mc
                import gc
                gc.collect()
                self._ni_full_mc = SW.MmapModelCommitmentStore.open_readonly(mmap_d)
            else:
                raise RuntimeError("Missing full model commitment store for NI witness extraction")
            return self._ni_full_mc

    def _record_operator_metric(self, entry: dict) -> None:
        line = json.dumps(entry, separators=(",", ":")) + "\n"
        with self._metrics_lock:
            self._metrics_fp.write(line)
            self._metrics_fp.flush()

    def handle_generate(self, body: dict, on_delta=None) -> dict:
        from vllm import SamplingParams

        fpn_req = body.get("fpn") or {}
        if "c_ext" in fpn_req:
            raise ValueError("precommit_challenge_forbidden")
        try:
            chal_mode = NCS.resolve_challenge_mode(fpn_req, self.default_challenge_mode)
        except ValueError as exc:
            raise ValueError("invalid_request") from exc

        nonce_hex = str(fpn_req.get("nonce") or secrets.token_hex(16)).lower()
        try:
            nc = bytes.fromhex(nonce_hex)[:16].ljust(16, b"\x00")
        except Exception as exc:
            raise ValueError("invalid_request") from exc
        ns = b"" if chal_mode == NCS.NI_MODE else secrets.token_bytes(16)

        turn = int(fpn_req.get("turn", 0))
        if turn < 0:
            raise ValueError("invalid_request")
        want_stateful = bool(fpn_req.get("stateful", False)) or turn > 0
        if turn == 0:
            st_prev_bytes = bytes(32)
            hist_tokens: list[int] = []
            prev_st_words = np.zeros(self.env.n_st_anchor_blocks * 8, dtype=np.uint64)
            prev_pub_tok_used = 0
        else:
            try:
                st_prev_bytes = bytes.fromhex(str(fpn_req["st_prev"]))
            except Exception as exc:
                raise ValueError("invalid_state_blob") from exc
            if st_prev_bytes == bytes(32):
                raise ValueError("invalid_state_blob")
            raw_sb = str(fpn_req.get("state_blob", "")).strip()
            b64_expected_len = ((SS.STATE_BLOB_FIXED_BYTES + 2) // 3) * 4   # 10,924 chars
            hex_expected_len = SS.STATE_BLOB_FIXED_BYTES * 2                # 16,384 chars
            try:
                if len(raw_sb) == b64_expected_len:
                    blob_bytes = base64.b64decode(raw_sb, validate=True)
                elif len(raw_sb) == hex_expected_len:
                    blob_bytes = bytes.fromhex(raw_sb)
                else:
                    raise ValueError("invalid_state_blob")
            except Exception as exc:
                raise ValueError("invalid_state_blob") from exc
            try:
                prev_turn, hist_tokens, prev_st_words, prev_pub_tok_used = SS.unseal_multiturn_state(
                    self.wrap_key, blob_bytes,
                    expected_model_id_bytes=self.model_com.model_id_bytes,
                    expected_st_prev_bytes=st_prev_bytes,
                    return_pub_tok_used=True,
                )
            except Exception as exc:
                raise ValueError("invalid_state_blob") from exc
            if prev_turn != turn - 1:
                raise ValueError("invalid_state_blob")

        if "prompt_token_ids" in body:
            if "messages" in body or "input" in body:
                raise ValueError("invalid_request")
            if not isinstance(body["prompt_token_ids"], list):
                raise ValueError("invalid_request")
            req_tokens = [int(x) for x in body["prompt_token_ids"]]
            enable_thinking = bool(fpn_req.get("thinking", False))
        else:
            txt, enable_thinking = render_public_chat_text(body)
            req_tokens = [int(x) for x in self.tok.encode(txt, add_special_tokens=False)]

        max_tokens = body.get("max_tokens")
        if max_tokens is None:
            max_tokens = body.get("max_completion_tokens", body.get("max_output_tokens", 32))
        max_tokens = int(max_tokens)
        if max_tokens < 0:
            raise ValueError("invalid_request")

        # Deterministic PUBLIC-ONLY envelope admission check (zero dependence on private `n_sys` or `n_cot`!):
        pub_sys_cap = self.menv.sys_blocks * 8
        gen_cap_this_turn = 1 if max_tokens == 0 else ((PUBLIC_COT_ENVELOPE if enable_thinking else 0) + max_tokens + 1)
        pub_worst_exec = pub_sys_cap + prev_pub_tok_used + turn * (PUBLIC_COT_ENVELOPE + 1) + len(req_tokens) + max(0, gen_cap_this_turn - 1)
        pub_worst_next_hist = prev_pub_tok_used + (turn + 1) * (PUBLIC_COT_ENVELOPE + 1) + len(req_tokens) + max_tokens
        if (
            pub_worst_exec > self.env.t_pad
            or pub_worst_next_hist > self.env.hist_blocks * 8
            or pub_worst_exec >= (1 << self.env.tok_bits) - 64
        ):
            raise ValueError("context_capacity_exceeded")

        prompt_ids = list(self.sys_tokens) + list(hist_tokens) + list(req_tokens)

        temperature = float(body.get("temperature", 0.0))
        top_p = float(body.get("top_p", 1.0))

        with self._chal_lock:
            if self._shutting_down:
                raise ServerShuttingDownError("server_shutting_down")

        try:
            pol = JD.extract_strict_policy_from_request(body)
        except ValueError as exc:
            raise ValueError("invalid_schema") from exc

        if pol is not None:
            schema_obj, schema_prefix_bytes, schema_suffix_bytes, policy_kind = pol
            if enable_thinking:
                raise ValueError("thinking_with_strict_schema_unsupported")
            try:
                sdfa, dfa_root = self._get_or_compile_schema_dfa(
                    schema_obj, prefix_bytes=schema_prefix_bytes, suffix_bytes=schema_suffix_bytes,
                )
            except ValueError as exc:
                raise ValueError("invalid_schema") from exc
            dfa_active = 1
        else:
            schema_obj = None
            schema_prefix_bytes = b""
            schema_suffix_bytes = b""
            policy_kind = None
            sdfa = None
            dfa_root = (0, 0, 0, 0)
            dfa_active = 0

        stop_ids = [self.eos_id]
        if body.get("tools") or fpn_req.get("allow_tool_stop", True):
            stop_ids.append(self.tool_end_id)

        proof_id = secrets.token_hex(16)
        t_start = time.perf_counter()
        post_gen_held = False
        try:
            if max_tokens == 0:
                sp0 = SamplingParams(n=1, temperature=0.0, max_tokens=1, detokenize=False)
                rid, _out, gen_tmp, handle, mounted_prefix_pages = self.loop.run(prompt_ids, sp0)
                post_gen_held = True
                fwd_toks = [int(t) for t in (list(prompt_ids) + list(gen_tmp[: max(0, handle.n_tokens - len(prompt_ids))]))]
                cot_tokens: list[int] = []
                vis_tokens: list[int] = []
                stop_tokens: list[int] = []
                finish_code = 1
                finish_str = "length"
            else:
                vllm_max = max_tokens + (self.priv_max_cot if enable_thinking else 0)
                sp_kwargs: dict = dict(
                    n=1,
                    temperature=temperature,
                    top_p=top_p,
                    max_tokens=vllm_max,
                    stop_token_ids=stop_ids,
                    include_stop_str_in_output=True,
                    ignore_eos=False,
                    detokenize=False,
                )
                if schema_obj is not None:
                    try:
                        from vllm.sampling_params import StructuredOutputsParams
                        if policy_kind == "strict_tools":
                            from xgrammar import StructuralTag
                            from xgrammar.structural_tag import JSONSchemaFormat, TagFormat
                            st_tag = StructuralTag(
                                format=TagFormat(
                                    begin="<tool_call>",
                                    content=JSONSchemaFormat(json_schema=schema_obj),
                                    end="",
                                )
                            )
                            sp_kwargs["structured_outputs"] = StructuredOutputsParams(
                                structural_tag=st_tag.model_dump_json(),
                                disable_any_whitespace=True,
                            )
                        else:
                            sp_kwargs["structured_outputs"] = StructuredOutputsParams(
                                json=schema_obj,
                                disable_any_whitespace=True,
                            )
                    except Exception:
                        pass

                step_cb = None
                inc_utf8 = None
                if on_delta is not None and policy_kind != "strict_tools":
                    emitted_vis_idx = [0]
                    inc_utf8 = codecs.getincrementaldecoder("utf-8")("replace")

                    def _step_cb(o_step) -> None:
                        cur_ids = [int(x) for x in o_step.outputs[0].token_ids]
                        if enable_thinking:
                            if THINK_END_ID not in cur_ids:
                                return
                            ci_s = cur_ids.index(THINK_END_ID) + 1
                            if ci_s > self.priv_max_cot:
                                return
                            after_s = cur_ids[ci_s:]
                        else:
                            after_s = cur_ids
                        vis_prefix = []
                        for tk_s in after_s[:max_tokens]:
                            if tk_s == self.eos_id or tk_s == self.tool_end_id:
                                break
                            vis_prefix.append(tk_s)
                        if len(vis_prefix) > emitted_vis_idx[0]:
                            new_toks = vis_prefix[emitted_vis_idx[0]:]
                            emitted_vis_idx[0] = len(vis_prefix)
                            raw_chunk = b"".join(
                                self.token_bytes[tk_s]
                                for tk_s in new_toks
                                if 0 <= tk_s < len(self.token_bytes) and self.token_bytes[tk_s] is not None
                            )
                            if raw_chunk:
                                txt_delta = inc_utf8.decode(raw_chunk, final=False)
                                if txt_delta:
                                    on_delta(txt_delta)

                    step_cb = _step_cb

                rid, _out, gen_ids, handle, mounted_prefix_pages = self.loop.run(
                    prompt_ids, SamplingParams(**sp_kwargs), on_out=step_cb,
                )
                if inc_utf8 is not None:
                    tail_txt = inc_utf8.decode(b"", final=True)
                    if tail_txt:
                        on_delta(tail_txt)
                post_gen_held = True

                fwd_all = list(prompt_ids) + list(gen_ids)
                fwd_toks = [int(t) for t in fwd_all[:handle.n_tokens]]

                # Split `gen_ids` into `(cot_tokens, after_cot)` enforcing exact `</think>` boundary!
                if enable_thinking:
                    if THINK_END_ID in gen_ids and (gen_ids.index(THINK_END_ID) + 1) <= self.priv_max_cot:
                        ci = gen_ids.index(THINK_END_ID) + 1
                        cot_tokens, after_cot = list(gen_ids[:ci]), list(gen_ids[ci:])
                    elif len(gen_ids) >= self.priv_max_cot:
                        cot_tokens, after_cot = list(gen_ids[:self.priv_max_cot]), []
                    else:
                        self._release_runner_handle(rid)
                        return {
                            "provable": False,
                            "refusal_reason": "thinking_aborted_before_think_end",
                            "vis_text": "",
                            "vis_tokens": [],
                            "finish_reason": "stop",
                        }
                else:
                    cot_tokens, after_cot = [], list(gen_ids)

                # Strip genuine engine-emitted terminal `eos_id` / `tool_end_id` into PRIVATE `stop_tokens`!
                if after_cot and after_cot[-1] == self.tool_end_id and len(after_cot) - 1 <= max_tokens:
                    vis_tokens = [int(x) for x in after_cot[:-1]]
                    stop_tokens = [int(self.tool_end_id)]
                    finish_code, finish_str = 2, "tool_use"
                elif after_cot and after_cot[-1] == self.eos_id and len(after_cot) - 1 <= max_tokens:
                    vis_tokens = [int(x) for x in after_cot[:-1]]
                    stop_tokens = [int(self.eos_id)]
                    finish_code, finish_str = 0, "stop"
                else:
                    vis_tokens = [int(x) for x in after_cot[:max_tokens]]
                    stop_tokens = []
                    finish_code, finish_str = 1, "length"

            vis_text = self.tok.decode(vis_tokens, skip_special_tokens=False) if vis_tokens else ""

            if schema_obj is not None:
                if finish_code == 1 or not vis_tokens:
                    self._release_runner_handle(rid)
                    return {
                        "provable": False,
                        "refusal_reason": "schema_truncated_by_max_tokens",
                        "vis_text": vis_text,
                        "vis_tokens": vis_tokens,
                        "finish_reason": "length",
                    }
                if policy_kind == "strict_tools" and finish_code != 2:
                    self._release_runner_handle(rid)
                    return {
                        "provable": False,
                        "refusal_reason": "strict_tool_not_invoked",
                        "vis_text": vis_text,
                        "vis_tokens": vis_tokens,
                        "finish_reason": finish_str,
                    }
                if len(vis_tokens) > self.env.max_dfa_vis:
                    self._release_runner_handle(rid)
                    return {
                        "provable": False,
                        "refusal_reason": "schema_exceeds_max_dfa_vis",
                        "vis_text": vis_text,
                        "vis_tokens": vis_tokens,
                        "finish_reason": finish_str,
                    }
                if sdfa is not None:
                    if any(t < 0 or t >= len(self.token_bytes) or self.token_bytes[t] is None for t in vis_tokens):
                        self._release_runner_handle(rid)
                        return {
                            "provable": False,
                            "refusal_reason": "schema_validation_failed",
                            "vis_text": vis_text,
                            "vis_tokens": vis_tokens,
                            "finish_reason": finish_str,
                        }
                    raw_vis_bytes = b"".join(self.token_bytes[t] for t in vis_tokens)  # type: ignore[arg-type]
                    try:
                        decoded_from_raw = raw_vis_bytes.decode("utf-8")
                    except UnicodeDecodeError:
                        decoded_from_raw = None
                    if decoded_from_raw != vis_text or not sdfa.accepts_bytes(raw_vis_bytes):
                        self._release_runner_handle(rid)
                        return {
                            "provable": False,
                            "refusal_reason": "schema_validation_failed",
                            "vis_text": vis_text,
                            "vis_tokens": vis_tokens,
                            "finish_reason": finish_str,
                        }

            t_gen = time.perf_counter() - t_start

            all_gen_tokens = list(cot_tokens) + list(vis_tokens) + list(stop_tokens)
            next_hist = list(hist_tokens) + list(req_tokens) + all_gen_tokens
            next_pub_tok_used = prev_pub_tok_used + len(req_tokens) + len(vis_tokens)

            st_prev_fp4 = FTC.FullInferenceStatement._bytes32_to_fp4(st_prev_bytes)
            req_dig = FTC.hash_token_seq(req_tokens)
            vis_dig = FTC.hash_token_seq(vis_tokens)
            rd2 = (
                int.from_bytes(req_dig[0:8], "little") % FMC.P,
                int.from_bytes(req_dig[8:16], "little") % FMC.P,
            )
            vd2 = (
                int.from_bytes(vis_dig[0:8], "little") % FMC.P,
                int.from_bytes(vis_dig[8:16], "little") % FMC.P,
            )
            temp_sc = int(round(temperature * 65536.0))
            topp_sc = int(round(top_p * 1048576.0))

            t_c0 = time.perf_counter()
            try:
                if chal_mode == NCS.NI_MODE:
                    if post_gen_held:
                        self.loop.dec_post_gen()
                        post_gen_held = False
                    mc_ni = self._get_ni_model_com()
                    unp_ni = PSB.unpack_pagestore_raw_u16(handle, self.sess.layout, fwd_toks, keep_numpy_copy=True)
                    with self._trace_lock:
                        tc_ni = PSB.build_unified_trace_from_pagestore(
                            unp_ni.raw_u16_mat, self.sess.layout, self.env, mc_ni, self.proj,
                            n_prompt=len(prompt_ids), gen_tokens=all_gen_tokens,
                            root_only=False, B=self.B_gpu,
                        )
                        trace_root_fp4 = tc_ni.trace_root
                        st_new_fp4, next_st_words = FTC.compute_st_new_fp4(
                            st_prev_fp4, self.model_com.model_id, trace_root_fp4, dfa_root,
                            req_horner_digest_fp2=rd2, vis_horner_digest_fp2=vd2,
                            n_req=len(req_tokens), n_vis=len(vis_tokens),
                            finish_reason=finish_code, max_tokens=max_tokens,
                            temperature_scaled=temp_sc, top_p_scaled=topp_sc,
                            dfa_active=dfa_active, hist_blocks=self.env.hist_blocks,
                            next_hist_tokens=next_hist, return_words=True, B=self.B_gpu,
                        )
                    del unp_ni
                else:
                    post_gen_held = False
                    trace_root_fp4, salt_seed, st_new_fp4, next_st_words = self.commit_batcher.submit(
                        handle,
                        fwd_toks,
                        len(prompt_ids),
                        all_gen_tokens,
                        st_meta={
                            "st_prev_fp4": st_prev_fp4,
                            "dfa_root": dfa_root,
                            "rd2": rd2,
                            "vd2": vd2,
                            "n_req": len(req_tokens),
                            "n_vis": len(vis_tokens),
                            "finish_reason": finish_code,
                            "max_tokens": max_tokens,
                            "temp_sc": temp_sc,
                            "topp_sc": topp_sc,
                            "dfa_active": dfa_active,
                            "next_hist": next_hist,
                        },
                        u16_path=None,
                        from_engine_loop=True,
                    )
            except Exception:
                if chal_mode == NCS.NI_MODE:
                    NCS._release_pagestore(self.sess.store, rid, True)
                self._release_runner_handle(rid)
                raise
        finally:
            if post_gen_held:
                self.loop.dec_post_gen()
        st_new_bytes = FTC.FullInferenceStatement._root_bytes(st_new_fp4)
        stmt_pre = FTC.FullInferenceStatement(
            challenge_mode=chal_mode,
            model_id=self.model_com.model_id,
            trace_root=trace_root_fp4,
            dfa_root=dfa_root,
            st_prev=st_prev_bytes,
            st_new=st_new_bytes,
            nonce_c=nc,
            nonce_s=ns,
            req_tokens=req_tokens,
            vis_tokens=vis_tokens,
            finish_reason=finish_code,
            max_tokens=max_tokens,
            temperature_scaled=temp_sc,
            top_p_scaled=topp_sc,
            dfa_active=dfa_active,
            dfa_init_state=0,
            c_ext=b"" if chal_mode == NCS.NI_MODE else bytes(32),
        )
        t_commit = time.perf_counter() - t_c0

        if chal_mode == NCS.NI_MODE:
            # One-shot `NI` (`challenge_mode = 0`): extract compact `~1-2 MB` witness slice directly
            # into `Spool` and IMMEDIATELY (`0 s`) release raw `PageStore` activation pages!
            try:
                stmt_pre = NCS.to_ni_statement(stmt_pre)
                dfa_tree_ni, dfa_nq_ni, dfa_acc_ni = None, None, None
                if sdfa is not None:
                    with self._trace_lock:
                        dfa_tree_ni, dfa_nq_ni, _, dfa_acc_ni = JD.build_schema_dfa_merkle_tree(
                            self.env, sdfa, self.token_bytes, B=self.B_gpu,
                        )

                def take_trace():
                    nonlocal tc_ni
                    trace = tc_ni
                    del tc_ni
                    return trace

                ni_job = NCS.extract_ni_compact_job_and_release(
                    proof_id=proof_id,
                    env=self.env,
                    stmt=stmt_pre,
                    model_com=mc_ni,
                    trace_com=take_trace,
                    cot_tokens=cot_tokens,
                    dfa_tree=dfa_tree_ni,
                    hist_tokens=hist_tokens,
                    stop_tokens=stop_tokens,
                    prev_st_words=prev_st_words,
                    next_st_words=next_st_words,
                    dfa_next_q=dfa_nq_ni,
                    dfa_accept_after=dfa_acc_ni,
                    store=self.sess.store,
                    runner_rid=rid,
                    spool=self.spool,
                    B=self.B_gpu,
                )
            finally:
                NCS._release_pagestore(self.sess.store, rid, True)
                self._release_runner_handle(rid)

            state_blob = (
                SS.seal_multiturn_state(
                    self.wrap_key,
                    model_id_bytes=self.model_com.model_id_bytes,
                    st_new_bytes=st_new_bytes,
                    turn=turn,
                    history_tokens=next_hist,
                    st_anchor_words=next_st_words,
                    pub_tok_used=next_pub_tok_used,
                )
                if want_stateful
                else None
            )

            self._record_operator_metric({
                "proof_id": proof_id,
                "mode": "ni",
                "mounted_prefix_pages": int(mounted_prefix_pages),
                "generate_s": round(t_gen, 4),
                "trace_commit_s": round(t_commit, 4),
                "ni_extract_s": round(ni_job.extract_s, 4),
                "ni_job_bytes": int(ni_job.job_bytes),
                "ni_pages_trimmed": int(ni_job.pages_trimmed),
                "ni_release_to_return_s": round(time.monotonic() - ni_job.released_at, 4),
                "pagestore_open_requests_after_release": len(self.sess.store.open_ids()),
                "pagestore_bytes_stored_after_release": int(getattr(self.sess.store, "bytes_stored", -1)),
                "engine_steps": int(self.loop.steps),
            })
            return {
                "provable": True,
                "proof_id": proof_id,
                "vis_tokens": vis_tokens,
                "vis_text": vis_text,
                "finish_reason": finish_str,
                "finish_code": finish_code,
                "receipt": ni_job.receipt,
                "state_blob_b64": base64.b64encode(state_blob).decode("ascii") if want_stateful else None,
            }

        state_blob = (
            SS.seal_multiturn_state(
                self.wrap_key,
                model_id_bytes=self.model_com.model_id_bytes,
                st_new_bytes=st_new_bytes,
                turn=turn,
                history_tokens=next_hist,
                st_anchor_words=next_st_words,
                pub_tok_used=next_pub_tok_used,
            )
            if want_stateful
            else None
        )

        receipt = SS.build_online_receipt(proof_id=proof_id, stmt=stmt_pre)

        metric_entry = {
            "proof_id": proof_id,
            "mounted_prefix_pages": int(mounted_prefix_pages),
            "generate_s": round(t_gen, 4),
            "trace_commit_s": round(t_commit, 4),
            "engine_steps": int(self.loop.steps),
        }

        now_ts = time.time()
        n_exec_cap = len(prompt_ids) + max(0, len(all_gen_tokens) - 1)
        await_disk = {
            "v": 3,
            "proof_id": proof_id,
            "runner_rid": rid,
            "env": self.env,
            "stmt_pre": stmt_pre,
            "c_pre_hex": stmt_pre.c_pre().hex(),
            "full_forwarded_tokens": fwd_toks,
            "forwarded_tokens": fwd_toks[:n_exec_cap],
            "n_prompt": len(prompt_ids),
            "all_gen_tokens": all_gen_tokens,
            "salt_seed": salt_seed,
            "hist_tokens": hist_tokens,
            "cot_tokens": cot_tokens,
            "stop_tokens": stop_tokens,
            "prev_st_words": prev_st_words,
            "next_st_words": next_st_words,
            "schema": schema_obj,
            "schema_prefix_bytes": schema_prefix_bytes,
            "schema_suffix_bytes": schema_suffix_bytes,
            "created": now_ts,
            "last_access": now_ts,
        }
        fin_aw = self._awaiting_dir / f"{proof_id}.pkl"
        tmp_aw = self._awaiting_dir / f".{proof_id}.{secrets.token_hex(4)}.pkl.tmp"
        fd_aw = os.open(str(tmp_aw), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        os.fchmod(fd_aw, 0o600)
        with os.fdopen(fd_aw, "wb") as f_aw_tmp:
            pickle.dump(await_disk, f_aw_tmp, protocol=pickle.HIGHEST_PROTOCOL)
            f_aw_tmp.flush()
        with self._chal_lock:
            if self._shutting_down:
                tmp_aw.unlink(missing_ok=True)
                self._release_runner_handle(rid)
                raise ServerShuttingDownError("server_shutting_down")
            os.replace(tmp_aw, fin_aw)
            self._in_ram_rids.add(rid)
            self._awaiting_challenge[proof_id] = await_disk
            self._prune_awaiting_locked(now_ts)
        self._record_operator_metric(metric_entry)

        return {
            "provable": True,
            "proof_id": proof_id,
            "vis_tokens": vis_tokens,
            "vis_text": vis_text,
            "finish_reason": finish_str,
            "finish_code": finish_code,
            "receipt": receipt,
            "state_blob_b64": base64.b64encode(state_blob).decode("ascii") if want_stateful else None,
        }

    @staticmethod
    def _valid_proof_id(proof_id: str) -> bool:
        return len(proof_id) == 32 and all(c in "0123456789abcdef" for c in proof_id)

    def submit_client_challenge(self, proof_id: str, c_pre_hex: str, c_ext_hex: str) -> tuple[int, dict]:
        """Crash-safe one-shot Phase-2 endpoint binding client-supplied post-commitment `c_ext`:
        loads persisted `.u16` capture slice (works identically before and after server restart!),
        durably writes `pending/<id>.job` to `Spool` BEFORE recording `challenged/<id>.done`
        and unlinking `awaiting_challenge/<id>.{pkl,u16}` (zero crash window!)."""
        if not self._valid_proof_id(str(proof_id)):
            return 404, {"error": "unknown_proof_id"}
        try:
            c_ext_b = bytes.fromhex(str(c_ext_hex))
        except Exception:
            return 400, {"error": "invalid_c_ext"}
        if len(c_ext_b) != 32 or c_ext_b == bytes(32):
            return 400, {"error": "invalid_c_ext"}

        with self._chal_lock:
            done_marker = self._challenged_dir / f"{proof_id}.done"
            if proof_id in self._challenged_ids or done_marker.exists() or self.spool.status(proof_id)[0] != "unknown":
                return 409, {"error": "challenge_already_bound"}
            if not self._has_valid_awaiting_locked(proof_id):
                return 404, {"error": "unknown_proof_id"}
            rec = self._awaiting_challenge[proof_id]
            if str(c_pre_hex).lower() != rec["c_pre_hex"]:
                return 409, {"error": "c_pre_mismatch"}

            stmt: FTC.FullInferenceStatement = rec["stmt_pre"]
            stmt.c_ext = c_ext_b
            n_exec_cap = len(rec["forwarded_tokens"])
            runner_rid = str(rec.get("runner_rid", ""))
            h_ch = self.sess.store.handle(runner_rid) if runner_rid else None
            if h_ch is not None:
                unp_ch = PSB.unpack_pagestore_raw_u16(h_ch, self.sess.layout, rec["full_forwarded_tokens"], keep_numpy_copy=True)
                raw_u16 = np.ascontiguousarray(unp_ch.raw_u16_mat[:n_exec_cap])
            else:
                u16_p = self._awaiting_dir / f"{proof_id}.u16"
                raw_u16 = np.ascontiguousarray(PSB.read_atomic_u16(u16_p)[:n_exec_cap])
            self.spool.submit(proof_id, {
                "v": 3,
                "proof_id": proof_id,
                "env": rec["env"],
                "stmt": stmt,
                "raw_u16_mat": raw_u16,
                "layout": self.sess.layout,
                "forwarded_tokens": rec["forwarded_tokens"],
                "n_prompt": rec["n_prompt"],
                "all_gen_tokens": rec["all_gen_tokens"],
                "salt_seed": rec["salt_seed"],
                "hist_tokens": rec["hist_tokens"],
                "cot_tokens": rec["cot_tokens"],
                "stop_tokens": rec["stop_tokens"],
                "prev_st_words": rec["prev_st_words"],
                "next_st_words": rec["next_st_words"],
                "schema": rec["schema"],
                "schema_prefix_bytes": rec.get("schema_prefix_bytes", b""),
                "schema_suffix_bytes": rec.get("schema_suffix_bytes", b""),
                "created": rec["created"],
            })
            _atomic_write_0600(done_marker, (c_ext_b.hex() + "\n").encode("utf-8"), fsync_file=True, fsync_parent=True)
            self._drop_awaiting_files_locked(proof_id)
            _fsync_dir_path(self._awaiting_dir)
            self._challenged_ids.add(proof_id)

        # Release cached online trace-commit scratch blocks so co-resident `prover_daemon` has maximum VRAM headroom!
        with self._trace_lock:
            torch.cuda.empty_cache()
            if self.B_gpu is not None and hasattr(self.B_gpu, "xp"):
                self.B_gpu.xp.get_default_memory_pool().free_all_blocks()

        return 202, {"status": "queued", "proof_id": proof_id, "stmt_digest": stmt.digest().hex()}


PUBLIC_ERROR_CODES = frozenset({
    "precommit_challenge_forbidden",
    "caller_system_role_unsupported",
    "unsupported_message_role",
    "invalid_state_blob",
    "context_capacity_exceeded",
    "invalid_schema",
    "thinking_with_strict_schema_unsupported",
    "invalid_request",
})


def _format_completion_payload(S: FpnV3VLLMServer, res: dict) -> dict:
    if not res.get("provable"):
        return {
            "object": "chat.completion",
            "model": S.release_channel,
            "choices": [{
                "index": 0,
                "message": {"role": "assistant", "content": res.get("vis_text", "")},
                "token_ids": res.get("vis_tokens", []),
                "finish_reason": res.get("finish_reason", "length"),
            }],
            "fpn_provable": False,
            "fpn_refusal_reason": res.get("refusal_reason"),
        }
    msg: dict = {"role": "assistant", "content": res["vis_text"]}
    if res["finish_reason"] == "tool_use":
        msg["tool_calls"] = [{"id": "call_" + res["proof_id"][:8], "type": "function", "function": {"raw": res["vis_text"]}}]
    payload: dict = {
        "id": "chatcmpl-" + res["proof_id"][:16],
        "object": "chat.completion",
        "created": int(time.time()),
        "model": S.release_channel,
        "choices": [{
            "index": 0,
            "message": msg,
            "token_ids": res["vis_tokens"],
            "finish_reason": res["finish_reason"],
        }],
        "fpn_provable": True,
        "fpn_receipt": res["receipt"],
    }
    if res.get("state_blob_b64") is not None:
        payload["fpn_state_blob"] = res["state_blob_b64"]
    return payload


def run_threaded_http_server(S: FpnV3VLLMServer, host: str, port: int) -> None:
    import http.server
    import signal
    import socket as _sock
    import urllib.parse

    MAX_HTTP_BODY_BYTES = 1 << 20
    inflight_cv = threading.Condition()
    inflight_box = [0]

    class _FpnHTTPServer(http.server.ThreadingHTTPServer):
        daemon_threads = True
        allow_reuse_address = True

        def server_bind(self):
            self.socket.setsockopt(_sock.SOL_SOCKET, _sock.SO_REUSEADDR, 1)
            super().server_bind()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def setup(self):
            super().setup()
            self.connection.setsockopt(_sock.IPPROTO_TCP, _sock.TCP_NODELAY, 1)

        def log_message(self, _fmt, *_args):
            return

        def _send_json(self, status: int, obj: dict) -> None:
            raw = json.dumps(obj, separators=(",", ":")).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        def _send_bytes(self, status: int, blob: bytes, media_type: str, extra_headers: dict[str, str]) -> None:
            self.send_response(status)
            self.send_header("Content-Type", media_type)
            self.send_header("Content-Length", str(len(blob)))
            for hk, hv in extra_headers.items():
                self.send_header(hk, hv)
            self.end_headers()
            self.wfile.write(blob)

        def _read_json_body(self) -> dict:
            if self.headers.get("Transfer-Encoding") is not None:
                raise ValueError("chunked_unsupported")
            clen = int(self.headers.get("Content-Length", "0"))
            if clen < 0 or clen > MAX_HTTP_BODY_BYTES:
                raise ValueError("body_too_large")
            raw = self.rfile.read(clen) if clen > 0 else b"{}"
            if len(raw) != clen:
                raise ValueError("truncated_body")
            return json.loads(raw.decode("utf-8"))

        def _start_sse_chunked(self) -> None:
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream; charset=utf-8")
            self.send_header("Cache-Control", "no-cache")
            self.send_header("Transfer-Encoding", "chunked")
            self.end_headers()
            self.wfile.flush()

        def _write_sse_chunk(self, event_bytes: bytes) -> None:
            hdr = f"{len(event_bytes):x}\r\n".encode("ascii")
            self.wfile.write(hdr + event_bytes + b"\r\n")
            self.wfile.flush()

        def _finish_sse_chunked(self) -> None:
            self.wfile.write(b"0\r\n\r\n")
            self.wfile.flush()

        def do_GET(self):
            with inflight_cv:
                inflight_box[0] += 1
            try:
                self._do_get_inner()
            finally:
                with inflight_cv:
                    inflight_box[0] -= 1
                    if inflight_box[0] == 0:
                        inflight_cv.notify_all()

        def _do_get_inner(self):
            path = urllib.parse.urlsplit(self.path).path
            if path == "/health":
                self._send_json(200, {"ok": True, "model_id": S.model_id_hex})
                return
            if path == "/v1/fpn/model":
                self._send_json(200, {
                    "release_channel": S.release_channel,
                    "model_id": S.model_id_hex,
                    "cudagraph": not S.args.enforce_eager,
                    "runner": S.runner_name,
                })
                return
            if path.startswith("/v1/proofs/"):
                tail = path[len("/v1/proofs/"):]
                if tail.endswith("/bundle_meta"):
                    pid = tail[:-len("/bundle_meta")]
                    if not S._valid_proof_id(pid):
                        self._send_json(404, {"status": "unknown"})
                        return
                    state, info = S.spool.status(pid)
                    if state == "unknown":
                        try:
                            with S._chal_lock:
                                if S._has_valid_awaiting_locked(pid):
                                    self._send_json(428, {"status": "awaiting_challenge"})
                                    return
                        except OSError:
                            self._send_json(500, {"status": "io_error"})
                            return
                        self._send_json(404, {"status": "unknown"})
                        return
                    if state in ("pending", "working"):
                        self._send_json(202, {"status": "pending"})
                        return
                    if state == "failed":
                        self._send_json(409, {"status": "withheld"})
                        return
                    self._send_json(200, {
                        "verify": info.get("verify"),
                        "circuit_root_hex": info.get("circuit_root_hex"),
                        "stmt_digest_hex": info.get("stmt_digest_hex"),
                        "proof_bytes": info.get("proof_bytes"),
                    })
                    return
                pid = tail
                if not S._valid_proof_id(pid):
                    self._send_json(404, {"status": "unknown"})
                    return
                state, info = S.spool.status(pid)
                if state == "unknown":
                    try:
                        with S._chal_lock:
                            if S._has_valid_awaiting_locked(pid):
                                self._send_json(428, {"status": "awaiting_challenge"})
                                return
                    except OSError:
                        self._send_json(500, {"status": "io_error"})
                        return
                if state == "ready":
                    blob = S.spool.ready_bytes(pid)
                    if blob is None:
                        self._send_json(409, {"status": "withheld"})
                        return
                    self._send_bytes(200, blob, "application/octet-stream", {
                        "x-fpn-proof-id": pid,
                        "x-fpn-circuit-root": str(info.get("circuit_root_hex", "")),
                        "x-fpn-stmt-digest": str(info.get("stmt_digest_hex", "")),
                    })
                    return
                if state in ("pending", "working"):
                    self._send_json(202, {"status": "pending"})
                    return
                if state == "failed":
                    self._send_json(409, {"status": "withheld"})
                    return
                self._send_json(404, {"status": "unknown"})
                return
            self._send_json(404, {"error": "not_found"})

        def do_POST(self):
            with inflight_cv:
                inflight_box[0] += 1
            try:
                path = urllib.parse.urlsplit(self.path).path
                if path in ("/v1/chat/completions", "/v1/responses", "/v1/messages"):
                    try:
                        body = self._read_json_body()
                    except Exception:
                        self._send_json(400, {"error": "invalid_request"})
                        return
                    want_stream = bool(body.get("stream", False))
                    sse_started = [False]
                    stream_id = "chatcmpl-" + secrets.token_hex(8)
                    stream_created = int(time.time())

                    def _on_sse_delta(delta_txt: str) -> None:
                        if not sse_started[0]:
                            self._start_sse_chunked()
                            sse_started[0] = True
                        chunk_obj = {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": stream_created,
                            "model": S.release_channel,
                            "choices": [{
                                "index": 0,
                                "delta": {"role": "assistant", "content": delta_txt},
                                "finish_reason": None,
                            }],
                        }
                        ev = b"data: " + json.dumps(chunk_obj, separators=(",", ":"), ensure_ascii=False).encode("utf-8") + b"\n\n"
                        self._write_sse_chunk(ev)

                    try:
                        res = S.handle_generate(body, _on_sse_delta if want_stream else None)
                    except ServerShuttingDownError:
                        if sse_started[0]:
                            err_ev = b"data: " + json.dumps({"error": "server_shutting_down"}, separators=(",", ":")).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
                            self._write_sse_chunk(err_ev)
                            self._finish_sse_chunked()
                        else:
                            self._send_json(503, {"error": "server_shutting_down"})
                        return
                    except ValueError as e:
                        code_str = str(e) if str(e) in PUBLIC_ERROR_CODES else "invalid_request"
                        print(f"[fpn-server] request rejected ({code_str}): {type(e).__name__}: {e}", file=sys.stderr,
                              flush=True)      # operator log only; the client sees the public code
                        self._send_json(400, {"error": code_str})
                        return
                    except Exception:
                        import traceback
                        traceback.print_exc(file=sys.stderr)
                        if sse_started[0]:
                            err_ev = b"data: " + json.dumps({"error": "internal_generation_error"}, separators=(",", ":")).encode("utf-8") + b"\n\ndata: [DONE]\n\n"
                            self._write_sse_chunk(err_ev)
                            self._finish_sse_chunked()
                        else:
                            self._send_json(500, {"error": "internal_generation_error"})
                        return
                    final_payload = _format_completion_payload(S, res)
                    if want_stream:
                        if not sse_started[0]:
                            self._start_sse_chunked()
                            sse_started[0] = True
                        fin_choice = final_payload["choices"][0]
                        fin_delta: dict = {}
                        if "tool_calls" in fin_choice.get("message", {}):
                            fin_delta["tool_calls"] = fin_choice["message"]["tool_calls"]
                        final_chunk: dict = {
                            "id": stream_id,
                            "object": "chat.completion.chunk",
                            "created": stream_created,
                            "model": S.release_channel,
                            "choices": [{
                                "index": 0,
                                "delta": fin_delta,
                                "message": fin_choice["message"],
                                "token_ids": fin_choice["token_ids"],
                                "finish_reason": fin_choice["finish_reason"],
                            }],
                            "fpn_provable": final_payload["fpn_provable"],
                        }
                        if "fpn_refusal_reason" in final_payload:
                            final_chunk["fpn_refusal_reason"] = final_payload["fpn_refusal_reason"]
                        if "fpn_receipt" in final_payload:
                            final_chunk["fpn_receipt"] = final_payload["fpn_receipt"]
                        if "fpn_state_blob" in final_payload:
                            final_chunk["fpn_state_blob"] = final_payload["fpn_state_blob"]
                        ev_fin = (
                            b"data: "
                            + json.dumps(final_chunk, separators=(",", ":"), ensure_ascii=False).encode("utf-8")
                            + b"\n\ndata: [DONE]\n\n"
                        )
                        self._write_sse_chunk(ev_fin)
                        self._finish_sse_chunked()
                        return
                    self._send_json(200, final_payload)
                    return
                if path.startswith("/v1/proofs/") and path.endswith("/challenge"):
                    pid = path[len("/v1/proofs/"):-len("/challenge")]
                    try:
                        body = self._read_json_body()
                    except Exception:
                        self._send_json(400, {"error": "invalid_request"})
                        return
                    code, resp = S.submit_client_challenge(pid, str(body.get("c_pre", "")), str(body.get("c_ext", "")))
                    self._send_json(code, resp)
                    return
                self._send_json(404, {"error": "not_found"})
            finally:
                with inflight_cv:
                    inflight_box[0] -= 1
                    if inflight_box[0] == 0:
                        inflight_cv.notify_all()

    httpd = _FpnHTTPServer((host, port), _Handler)

    def _on_term(_signum, _frame):
        threading.Thread(target=httpd.shutdown, daemon=True).start()

    signal.signal(signal.SIGTERM, _on_term)
    signal.signal(signal.SIGINT, _on_term)
    try:
        httpd.serve_forever(poll_interval=0.1)
    finally:
        httpd.server_close()
        drain_deadline = time.monotonic() + 90.0
        with inflight_cv:
            while inflight_box[0] > 0:
                rem = drain_deadline - time.monotonic()
                if rem <= 0:
                    break
                inflight_cv.wait(timeout=min(0.25, rem))
        S.flush_pending_spills()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--store", required=True)
    ap.add_argument("--spool", required=True)
    ap.add_argument("--release-channel", default="fpn-verified-v3")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8199)
    ap.add_argument("--gpu-memory-utilization", type=float, default=0.22)
    ap.add_argument("--ring-mib", type=int, default=2560)
    ap.add_argument("--page-store-mib", type=int, default=0, help="Host PageStore budget in MiB (0 = auto-size from host RAM)")
    ap.add_argument("--max-batched-tokens", type=int, default=512)
    ap.add_argument("--max-num-seqs", type=int, default=8)
    ap.add_argument("--commit-max-batch", type=int, default=0,
                    help="online C_pre batcher: max requests per batched root pass (0 = --max-num-seqs)")
    ap.add_argument("--commit-coalesce-busy-s", type=float, default=0.160,
                    help="online C_pre batcher: max coalescing wait while the engine is busy (the pass is host bound, "
                         "so larger batches committed between bursts cost less engine time)")
    ap.add_argument("--max-model-len", type=int, default=256)
    ap.add_argument("--tok-bits", type=int, default=9)
    ap.add_argument("--trace-tree-depth", type=int, default=22)
    ap.add_argument("--dfa-tree-depth", type=int, default=26)
    ap.add_argument("--dfa-state-bits", type=int, default=8)
    ap.add_argument("--max-dfa-vis", type=int, default=32)
    ap.add_argument("--hist-blocks", type=int, default=48)
    ap.add_argument("--priv-max-cot", type=int, default=128)
    ap.add_argument("--awaiting-ttl-s", type=float, default=600.0)
    ap.add_argument("--max-awaiting", type=int, default=24)
    ap.add_argument("--default-challenge-mode", choices=("post_commit", "ni"), default="post_commit")
    ap.add_argument("--tool-end-id", type=int, default=TOOL_END_ID)
    ap.add_argument("--system-prompt", default="You are a precise mathematical assistant.")
    ap.add_argument("--enforce-eager", action="store_true")
    args = ap.parse_args()

    srv = FpnV3VLLMServer(args)
    run_threaded_http_server(srv, args.host, args.port)


if __name__ == "__main__":
    main()
