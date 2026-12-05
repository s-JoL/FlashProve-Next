# SPDX-License-Identifier: Apache-2.0
"""The ONE `trace_root` builder of the unified `LLM_INFERENCE_V2` circuit (Dense + Sparse-MoE + Sinks + MLA).

Input is an *engine record* -- what a serving engine executed for one request -- and the committed model:

  * required per layer `l`: the residual stream `h_in[l]` (`l = 0..L`, `h_in[L] = h_L`), `h_mid[l]`, the attention
    output `o[l]` (committed decompressed-MHA head stride, MLA V padding zero) and the native `softmax_lse[l]`
    (FlashAttention `s_aux` `lse_tot` on sink layers);
  * optional per layer: `x_attn`, `x_mlp`, `q_raw`, `k_raw`, `v_raw`, `q_post`, `k_post`, `o_proj` (HF half-split head
    layout) and the FFN record `ffn[l] = {"ids": (n, k) routed experts, "a_routed": (n, k, ff_e), "a_shared":
    (n, ff_s)}` -- whatever is absent is computed locally from the serving weights (`unified_weights`).

Online (`fpn_vllm_server`): the vLLM capture carries `h_in, h_mid, o, q_post, lse` (+ `a` for dense MLP layers,
`expert_ids` for MoE layers); the builder derives the producer projections and the routed-expert intermediates of the
engine-chosen experts, and returns only `(trace_root, salt_seed)` (`root_only=True`).  Offline (prover daemon,
benchmarks, tests, self-consistent cheat engines): the SAME function with `root_only=False` returns the full
`FullTraceCommitment` whose leaves are bit-identical to the online root for the same record and salt seed.

Every leaf is quantized and hashed exactly once, here (State, slot-indexed FFN quadrant, KV pages, K_RAW, Q_LSE, Gen);
salts are derived from the per-request `salt_seed` so root-only and full builds agree bit-for-bit.
"""
from __future__ import annotations

import math
import secrets
from dataclasses import dataclass, field

import numpy as np

from ..circuit import poseidon2_merkle as P2M
from . import full_model_commit as FMC
from . import full_trace_commit as FTC

N_SLOTS = FMC.MOE_TOPK_MAX + 1
EPS = 1e-6


def _torch():
    import torch
    return torch


def _t(x, dev, dtype=None):
    torch = _torch()
    if isinstance(x, torch.Tensor):
        if str(x.device) == str(dev) or (str(dev) == "cuda" and x.device.type == "cuda"):
            return x if (dtype is None or x.dtype == dtype) else x.to(dtype=dtype)
        return x.to(device=dev, dtype=dtype) if dtype is not None else x.to(device=dev)
    a = torch.from_numpy(np.ascontiguousarray(x))
    return a.to(device=dev, dtype=dtype) if dtype is not None else a.to(device=dev)


# BATCH INVARIANCE.  The online batcher builds M requests in ONE padded pass and the offline prover rebuilds ONE
# request; their leaves must be bit-identical.  cuBLAS GEMMs and CUDA row reductions choose kernels / reduction trees
# by SHAPE, so a row's result can change with how many other rows share the call.  Every GEMM and every non-exact row
# reduction of the builder therefore runs on FIXED (FIXED_ROWS, ...) zero-padded row blocks: one kernel config for
# every pass, and within a fixed config a row's result does not depend on its position or its neighbours.
FIXED_ROWS = 1024           # token-row ops (projections, norms): one block per single request (n_exec <= t_pad)
FIXED_ROWS_EXPERT = 256     # routed-expert GEMMs (few rows per expert; a larger pad would waste compute)


def _fixed_rows(fn, *xs, rows: int = FIXED_ROWS):
    """`fn(*blocks)` over fixed `rows`-row blocks of the row-aligned inputs `xs` (zero padded), re-joined."""
    torch = _torch()
    n = int(xs[0].shape[0])
    if n == 0:
        return fn(*xs)
    pad = (-n) % rows
    if pad:
        xs = tuple(torch.cat([x, x.new_zeros((pad,) + tuple(x.shape[1:]))], 0) for x in xs)
    outs = [fn(*(x[i:i + rows] for x in xs)) for i in range(0, n + pad, rows)]
    return (outs[0] if len(outs) == 1 else torch.cat(outs, 0))[:n]


def _lin(x, w, b=None, *, rows: int = FIXED_ROWS):
    """Batch-invariant `F.linear` (fixed row blocks)."""
    F = _torch().nn.functional
    return _fixed_rows(lambda xb: F.linear(xb, w, b), x, rows=rows)


def _rms64(x, gam):
    """fp64 RMSNorm (`eps = 1e-6`) times gain -> float32 (batch-invariant: fixed row blocks)."""
    torch = _torch()
    g64 = gam.to(torch.float64)

    def _f(xb):
        xd = xb.to(torch.float64)
        return ((xd * torch.rsqrt(xd.pow(2).mean(dim=-1, keepdim=True) + EPS)) * g64).float()
    return _fixed_rows(_f, x)


def _pairs(t, hd: int):
    """Neox half-split -> adjacent rotary pairs on the last axis (`FMC.to_rotary_pairs`)."""
    torch = _torch()
    out = torch.empty_like(t)
    half = hd // 2
    out[..., 0::2] = t[..., :half]
    out[..., 1::2] = t[..., half:]
    return out


def _rope_pairs(x, c, s):
    """Adjacent-pair rotation in the committed layout: `x` (n, H, hd), `c` / `s` (n, hd) pair-duplicated."""
    torch = _torch()
    out = torch.empty_like(x)
    ce, se = c[:, None, 0::2], s[:, None, 0::2]
    xe, xo = x[..., 0::2], x[..., 1::2]
    out[..., 0::2] = xe * ce - xo * se
    out[..., 1::2] = xo * ce + xe * se
    return out


def _quant_rows(mat, width_pad: int, *, max_mag: int = FTC.DYN_MAX_QUANT_MAG, min_exp: int = -24, max_exp: int = 24):
    from .pagestore_bridge import _quantize_rows_dyadic_torch
    return _quantize_rows_dyadic_torch(mat, width_pad, max_mag=max_mag, min_exp=min_exp, max_exp=max_exp)


def _round_clip(x, e, mag):
    torch = _torch()
    if not isinstance(e, torch.Tensor):           # x * 2^e is exact in float32 (power-of-two scaling)
        return torch.round(x.float() * float(2.0 ** int(e))).clamp(-float(mag), float(mag)).to(torch.int16)
    return torch.round(torch.ldexp(x.float(), e.to(torch.int32))).clamp(-float(mag), float(mag)).to(torch.int16)


def resolve_engine_lse_unit(v0, s0, sinks=None):
    """Per request: does the engine report its t = 0 softmax LSE `v0` (M, nq) in log2 units (exp2 kernels) or natural
    log?  Judged against the exact t = 0 reference: the single-key score `s0` (M, nq), or on attention-sink layers the
    FlashAttention `s_aux` lse_tot = logaddexp(s0, sink_h) -- the ONE convention the capture emits on every row (the
    vLLM capture plugin lifts FlashInfer's keys-only decode LSE to lse_tot) and the circuit's `atn.lse_sink` commits.
    Natural log wins near-ties (`+2 nq` bias on log2).  Returns a boolean tensor (M,)."""
    torch = _torch()
    nq = int(v0.shape[1])
    ln2 = math.log(2.0)
    ref = s0 if sinks is None else torch.logaddexp(s0, sinks[None, :].to(s0.dtype))
    e_ln = _fixed_rows(lambda x: x.abs().sum(dim=-1), v0 - ref)
    e_l2 = _fixed_rows(lambda x: x.abs().sum(dim=-1), v0 * ln2 - ref) + 2.0 * nq
    return e_l2 < e_ln


@dataclass
class EngineRecord:
    """What the serving engine executed for one request (see module docstring); all arrays numpy or torch."""
    tokens: list
    n_prompt: int
    gen_tokens: list
    h_in: list
    h_mid: list
    o_attn: list
    lse: list
    lse_maybe_log2: bool = False            # vLLM FlashInfer may return log2-scaled LSE (resolved per layer)
    x_attn: list | None = None
    x_mlp: list | None = None
    q_raw: list | None = None
    k_raw: list | None = None
    v_raw: list | None = None
    q_post: list | None = None
    k_post: list | None = None
    o_proj: list | None = None
    ffn: list | None = None                 # per layer {"ids", "a_routed", "a_shared"} (entries may be None)
    x_final: object | None = None
    gen_logits: object | None = None
    ffn_cheat: dict | None = None           # self-consistent degraded FFN engine (white-box / cheat matrices only)
    meta: dict = field(default_factory=dict)


class _LazyRec(dict):
    """`trace.moe_rec[(t, l)]`: the engine's FFN record of one drawn `(t, l)`, re-derived on demand by the exact integer
    routing engine (`llm_v3_moe.moe_reference_forward`) on the committed weights, with the committed slot
    intermediates (`a_override`) and the engine-chosen experts (certified-box tie reconciliation, fail closed)."""

    def __init__(self, trace):
        super().__init__()
        self._tr = trace

    def __missing__(self, key):
        from ..circuit import llm_v3_moe as MOE
        t, l = int(key[0]), int(key[1])
        tr = self._tr
        mc = tr.mc_ref
        meta = mc.layer_meta[l]
        ids_row = None if tr.ffn_ids[l] is None else [int(e) for e in tr.ffn_ids[l][t] if int(e) >= 0]
        a_ovr = {j: (tr.uni_a_q[t, l, j], int(tr.uni_ea_b[t, l, j])) for j in range(N_SLOTS)
                 if int(tr.uni_ea_b[t, l, j]) != 88 or np.any(tr.uni_a_q[t, l, j])}
        cheat = tr.ffn_cheat
        rec = MOE.moe_reference_forward(
            mc, l, tr.x_mlp_f32[t, l], int(mc.norm_ex_biased[2 * l + 1]), cheat,
            captured_ids=(ids_row if (meta["is_moe"] and not cheat) else None),
            forced_ids=(ids_row if (meta["is_moe"] and cheat) else None), a_override=a_ovr)
        if meta["is_moe"] and ids_row is not None and sorted(rec["ids"]) != sorted(ids_row):
            raise ValueError(f"layer {l} token {t}: certified top-k {sorted(rec['ids'])} != engine experts {sorted(ids_row)}")
        self[key] = rec
        return rec


def build_unified_trace(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, rec: EngineRecord, weights,
                        *, salt_seed: bytes | None = None, root_only: bool = False, B=None):
    """Single-request view of `build_unified_traces`: `(trace_root_fp4, salt_seed)` when `root_only`, else the full
    `FullTraceCommitment`."""
    return build_unified_traces(env, mc, [rec], weights, salt_seeds=[salt_seed], root_only=root_only, B=B)[0]


def build_unified_traces(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, recs: list, weights, *,
                         salt_seeds: list | None = None, root_only: bool = False, B=None) -> list:
    """Quantize + hash every leaf of the 4-quadrant unified `trace_root` for `M` engine records in ONE batched pass
    (requests are padded to a common length; every per-request statistic -- KV / joint q-k exponents, log2-LSE
    resolution, leaf indices, salts -- stays strictly per request, so each root equals its single-request root).
    Returns `[(trace_root_fp4, salt_seed)]` when `root_only`, else `[FullTraceCommitment]` (requires `M == 1`)."""
    torch = _torch()
    torch.backends.cuda.matmul.allow_tf32 = False
    if hasattr(torch.backends.cuda.matmul, "allow_bf16_reduced_precision_reduction"):
        torch.backends.cuda.matmul.allow_bf16_reduced_precision_reduction = False
    M = len(recs)
    if not root_only and M != 1:
        raise ValueError("full traces are built one request at a time")
    g = mc.geom
    menv = env.menv
    L, d, hd, nq, nkv = g.n_layers, g.d_model, g.head_dim, g.n_q_heads, g.n_kv_heads
    gqa = nq // nkv
    is_mla = int(mc.cfg_vals["attn_kind"]) == 1
    kt, hd_max, skm = menv.k_tile, menv.head_dim_max, menv.s_k_max
    n_pages = env.n_kv_pages_max
    quarter = 1 << (env.trace_tree_depth - 2)
    half_q = quarter // 2
    n_prompt = [int(r.n_prompt) for r in recs]
    gens = [[int(x) for x in r.gen_tokens] for r in recs]
    n_gen = [len(x) for x in gens]
    n_gs = [max(1, x) for x in n_gen]
    n_exec = [n_prompt[m] + max(0, n_gen[m] - 1) for m in range(M)]
    for m in range(M):
        ne = n_exec[m]
        if ne < 1 or ne > env.t_pad:
            raise ValueError(f"n_exec={ne} outside [1, t_pad={env.t_pad}]")
        n_st, n_am = ne * (L + 1), ne * L * N_SLOTS * skm
        n_kv, n_kr, n_ql = n_pages * L * nkv, ne * L * nkv, ne * L * nq
        if n_st > quarter or n_am > quarter or n_kv > half_q or n_kr > half_q or n_ql > half_q or n_gs[m] > half_q:
            raise ValueError(f"trace_tree_depth={env.trace_tree_depth} insufficient (n_st={n_st}, n_am={n_am}, "
                             f"n_kv={n_kv}, n_kr={n_kr}, n_ql={n_ql}, n_gen={n_gs[m]})")
    seeds = [secrets.token_bytes(32) if (salt_seeds is None or salt_seeds[m] is None) else bytes(salt_seeds[m])
             for m in range(M)]
    dev = weights.device
    full = not root_only
    i16, i64 = torch.int16, torch.int64
    N = max(n_exec)
    T = M * N
    valid = torch.zeros((M, N), device=dev, dtype=torch.bool)
    for m in range(M):
        valid[m, :n_exec[m]] = True
    valid_f = valid.reshape(T)

    rc_p = _t(mc.rope_cos_q13[:N, :hd].astype(np.float32) / float(FMC.ROPE_SCALE), dev)
    rs_p = _t(mc.rope_sin_q13[:N, :hd].astype(np.float32) / float(FMC.ROPE_SCALE), dev)
    rc_b = rc_p.repeat(M, 1)
    rs_b = rs_p.repeat(M, 1)
    sm_scale = (float(mc.cfg_vals["inv_sqrt_dh_q14"]) / 16384.0) if is_mla else 1.0 / math.sqrt(float(hd))
    vh = int(mc.cfg_vals["v_head_dim"]) if is_mla else hd

    def _cat(get, cols=None):
        """Padded `(M * N, cols)` float32 batch of a per-request per-layer array (`get(rec)`; None if absent)."""
        parts = []
        for m, r in enumerate(recs):
            x = get(r)
            if x is None:
                return None
            x = _t(x, dev).float()[:n_exec[m]]
            x = x.reshape(x.shape[0], -1)
            if cols is not None:
                x = x[:, :cols]
            if x.shape[0] < N:
                x = torch.cat([x, torch.zeros((N - x.shape[0], x.shape[1]), device=dev)], 0)
            parts.append(x)
        return torch.cat(parts, 0)

    def _lay(attr, l):
        return lambda r: (None if getattr(r, attr) is None else getattr(r, attr)[l])

    # ------------------------------------------------------------------ 1. State (h_in, h_mid, o) quantization
    h_in_i16 = torch.zeros((T, L + 1, kt), device=dev, dtype=i16)
    h_mid_i16 = torch.zeros((T, L + 1, kt), device=dev, dtype=i16)
    o_attn_i16 = torch.zeros((T, L + 1, kt), device=dev, dtype=i16)
    ehin_b = torch.full((T, L + 1), FMC.SCALE_EXP_BIAS, device=dev, dtype=i64)
    ehmid_b = ehin_b.clone()
    eo_b = ehin_b.clone()
    h_in_i16[:, 0, :d] = _round_clip(_cat(_lay("h_in", 0), d), g.e_emb_biased - FMC.SCALE_EXP_BIAS, FMC.MAX_QUANT_MAG)
    ehin_b[:, 0] = g.e_emb_biased
    def _quant_layers(attr, l0, l1, cols, q_out, e_out, lo, chunk=8):
        """Quantization is row-wise, so `chunk` layers at a time go through ONE `_quant_rows` call (bit-identical
        to per-layer calls, far fewer launches; the chunk bounds the transient VRAM of large batches)."""
        last = None
        for c0 in range(l0, l1, chunk):
            ls = range(c0, min(l1, c0 + chunk))
            xs = [_cat(_lay(attr, l), cols) for l in ls]
            q_, e_ = _quant_rows(torch.cat(xs, 0) if len(xs) > 1 else xs[0], kt)
            o0 = lo + (c0 - l0)
            q_out[:, o0:o0 + len(ls)] = q_.view(len(ls), T, kt).transpose(0, 1)
            e_out[:, o0:o0 + len(ls)] = (e_ + FMC.SCALE_EXP_BIAS).view(len(ls), T).transpose(0, 1)
            last = xs[-1]
        return last

    hL = _quant_layers("h_in", 1, L + 1, d, h_in_i16, ehin_b, 1)
    _quant_layers("h_mid", 0, L, d, h_mid_i16, ehmid_b, 0)
    _quant_layers("o_attn", 0, L, nq * hd, o_attn_i16, eo_b, 0)

    # ------------------------------------------------------------------ 2. attention producer + KV / Q_LSE / K_RAW
    k_pages = torch.zeros((M, n_pages, L, nkv, FTC.KV_PAGE_TOKS, hd_max), device=dev, dtype=i16)
    v_pages = torch.zeros_like(k_pages)
    ek_b = torch.full((M, L, nkv), FMC.SCALE_EXP_BIAS, device=dev, dtype=i64)
    ev_b = ek_b.clone()
    q_raw_i16 = torch.zeros((T, L, nq, hd_max), device=dev, dtype=i16)
    eqr_b = torch.full((T, L, nq), FMC.SCALE_EXP_BIAS, device=dev, dtype=i64)
    k_raw_i16 = torch.zeros((T, L, nkv, hd_max), device=dev, dtype=i16)
    ekr_b = torch.full((T, L, nkv), FMC.SCALE_EXP_BIAS, device=dev, dtype=i64)
    lse_q8 = torch.zeros((T, L, nq), device=dev, dtype=i64)
    if full:
        x_attn_i16 = torch.zeros((T, L, kt), device=dev, dtype=i16)
        x_mlp_i16 = torch.zeros((T, L, kt), device=dev, dtype=i16)
        q_post_i16 = torch.zeros((T, L, nq, hd_max), device=dev, dtype=i16)
        q_raw_f = torch.zeros((T, L, nq * hd), device=dev)
        k_raw_f = torch.zeros((T, L, nkv * hd), device=dev)
        v_raw_f = torch.zeros((T, L, nkv * hd), device=dev)
        o_proj_f = torch.zeros((T, L, d), device=dev)
        x_mlp_f = torch.zeros((T, L, d), device=dev)
        uni_a_q = torch.zeros((T, L, N_SLOTS, skm * kt), device=dev, dtype=i16)
    ln2 = math.log(2.0)
    gqa_idx = torch.arange(nq, device=dev) // gqa
    lse_conv = []
    uni_ea = torch.full((T, L, N_SLOTS), 88, device=dev, dtype=i64)
    ffn_ids_out: list = [None] * L
    Bk = P2M._p2_backend(B)
    on_gpu = getattr(Bk, "name", "") == "cupy" and hasattr(Bk, "p2_sponge_into_dev") and str(dev).startswith("cuda")
    hasher = _LeafHasher(env, Bk, on_gpu, seeds, n_exec, n_gs, L, nq, nkv, N)
    cheat = [r.ffn_cheat or {} for r in recs]
    lse_flag = torch.tensor([bool(r.lse_maybe_log2) for r in recs], device=dev)
    with torch.no_grad():
        for l in range(L):
            W = weights.layer(l)
            xa = _cat(_lay("x_attn", l), d)
            if xa is None:
                xa = _rms64(_cat(_lay("h_in", l), d), _t(W["in_norm"], dev))
            xa_b = xa.to(torch.bfloat16)
            qr_g = _cat(_lay("q_raw", l))
            if qr_g is not None:
                qr_p = _pairs(qr_g.view(T, nq, hd), hd)
                kr_p = _pairs(_cat(_lay("k_raw", l)).view(T, nkv, hd), hd)
                vr2 = _cat(_lay("v_raw", l))
                qp_p = _pairs(_cat(_lay("q_post", l)).view(T, nq, hd), hd)
                kp_p = _pairs(_cat(_lay("k_post", l)).view(T, nkv, hd), hd)
            elif is_mla:
                M_ = W["mla"]
                nope = int(mc.cfg_vals["qk_nope_head_dim"])
                rope_d = int(mc.cfg_vals["qk_rope_head_dim"])
                kvl = int(mc.cfg_vals["kv_lora_rank"])
                if "q_a" in M_:
                    qa = _lin(xa_b, M_["q_a"]).float()
                    q = _lin(_rms64(qa, M_["q_a_ln"]).to(torch.bfloat16), M_["q_b"]).float()
                else:
                    q = _lin(xa_b, M_["q"]).float()
                kva = _lin(xa_b, M_["kv_a"]).float()
                ckv, kpe = kva[:, :kvl], kva[:, kvl:kvl + rope_d]
                kvb = _lin(_rms64(ckv, M_["kv_a_ln"]).to(torch.bfloat16), M_["kv_b"]).float()
                kvb = kvb.view(T, nq, nope + vh)
                q3 = q.view(T, nq, hd)                                       # committed layout [nope | rope pairs]
                k3 = torch.cat([kvb[..., :nope], kpe[:, None, :].expand(T, nq, rope_d)], dim=-1)
                v3 = torch.zeros((T, nq, hd), device=dev)
                v3[..., :vh] = kvb[..., nope:]
                qr_p, kr_p = q3, k3
                qp_p, kp_p = _rope_pairs(q3, rc_b, rs_b), _rope_pairs(k3, rc_b, rs_b)
                vr2 = v3.reshape(T, nq * hd)
            else:
                qr = _lin(xa_b, W["wq"], W.get("bq")).float()
                kr_b = _lin(xa_b, W["wk"], W.get("bk"))
                vr2 = _lin(xa_b, W["wv"], W.get("bv")).float()
                k3 = kr_b.view(T, nkv, hd)
                if W.get("k_norm") is not None:
                    kn = _fixed_rows(lambda kb: (kb.float() * torch.rsqrt(kb.float().pow(2).mean(dim=-1, keepdim=True) + EPS))
                                     .to(torch.bfloat16) * W["k_norm"].to(torch.bfloat16)[None, None, :], k3)
                else:
                    kn = k3
                kn_p = _pairs(kn.float(), hd)
                kp_p = _rope_pairs(kn_p.to(torch.bfloat16).float(), rc_b, rs_b)
                qr_p = _pairs(qr.view(T, nq, hd), hd)
                kr_p = _pairs(k3.float(), hd)
                qp_g = _cat(_lay("q_post", l), nq * hd)
                if qp_g is not None:
                    qp_p = _pairs(qp_g.view(T, nq, hd), hd)
                else:
                    q3 = qr.view(T, nq, hd)
                    if W.get("q_norm") is not None:
                        q3 = _fixed_rows(lambda qb: (qb * torch.rsqrt(qb.pow(2).mean(dim=-1, keepdim=True) + EPS))
                                         * W["q_norm"][None, None, :], q3)
                    qp_p = _rope_pairs(_pairs(q3, hd), rc_b, rs_b)
            # zero the padding tokens (their values never reach a leaf, and must not move per-request exponents)
            vmask = valid_f[:, None, None]
            qr_p, kr_p, qp_p, kp_p = (torch.where(vmask, x, torch.zeros_like(x)) for x in (qr_p, kr_p, qp_p, kp_p))
            vr2 = torch.where(valid_f[:, None], vr2, torch.zeros_like(vr2))
            # Native engine LSE -> the committed natural-log LSE (FlashAttention `s_aux` lse_tot on sink layers, the
            # convention the capture emits on every row).  The engine's UNIT (log2 for exp2 kernels / natural log) is
            # resolved per request and layer at t = 0 against the exact single-key reference (resolve_engine_lse_unit).
            lse_l = _cat(_lay("lse", l), nq)
            if any(r.lse_maybe_log2 for r in recs):
                q0 = qp_p.view(M, N, nq, hd)[:, 0].double()
                k0 = kp_p.view(M, N, nkv, hd)[:, 0][:, gqa_idx].double()
                s0 = _fixed_rows(lambda a, b: (a * b).sum(dim=-1), q0, k0) * sm_scale     # (M, nq) = lse_keys(t=0)
                v0 = lse_l.view(M, N, nq)[:, 0].double()
                snk = None
                if int(mc.layer_meta[l].get("has_sink", 0)):
                    snk = _t(np.asarray(mc.vec_values(FMC.VK_SINKS, l)[:nq], dtype=np.float64), dev, torch.float64)
                use2 = resolve_engine_lse_unit(v0, s0, snk) & lse_flag
                scale = torch.where(use2, torch.full_like(v0[:, 0], ln2), torch.ones_like(v0[:, 0]))
                lse_l = (lse_l.view(M, N, nq).double() * scale[:, None, None]).view(T, nq).float()
                lse_conv.append(use2)
            lse_q8[:, l, :] = torch.round(lse_l.double() * 256.0).to(i64)
            # KV pages / q_raw / k_raw quantization (exact per-request `FullTraceCommitment` rules)
            v4 = vr2.view(M, N, nkv, hd).permute(0, 2, 1, 3).reshape(M * nkv, N * hd)
            vp_flat, ev_l = _quant_rows(v4, N * hd, min_exp=-16, max_exp=16)
            vp_q = vp_flat.view(M, nkv, N, hd).permute(0, 2, 1, 3).reshape(M, N, nkv, hd)
            ev_l = ev_l.view(M, nkv)
            if g.has_qk_norm:
                eq_l = torch.full((T,), int(mc.norm_eq_biased[2 * l]) - FMC.SCALE_EXP_BIAS, device=dev, dtype=i64)
                k4 = kp_p.view(M, N, nkv, hd).permute(0, 2, 1, 3).reshape(M * nkv, N * hd)
                kp_flat, ek_l = _quant_rows(k4, N * hd, min_exp=-16, max_exp=16)
                kp_q = kp_flat.view(M, nkv, N, hd).permute(0, 2, 1, 3).reshape(M, N, nkv, hd)
                ek_l = ek_l.view(M, nkv)
                qq, eqv = _quant_rows(qr_p.reshape(T * nq, hd), hd_max, max_mag=FTC.DYN_QRAW_MAX_MAG)
                kq, ekv = _quant_rows(kr_p.reshape(T * nkv, hd), hd_max, max_mag=FTC.DYN_QRAW_MAX_MAG)
                q_raw_i16[:, l] = qq.view(T, nq, hd_max)
                eqr_b[:, l] = (eqv + FMC.SCALE_EXP_BIAS).view(T, nq)
                k_raw_i16[:, l] = kq.view(T, nkv, hd_max)
                ekr_b[:, l] = (ekv + FMC.SCALE_EXP_BIAS).view(T, nkv)
            else:
                cat = torch.cat([qp_p.view(M, -1), kp_p.view(M, -1), qr_p.view(M, -1), kr_p.view(M, -1)], dim=1)
                _, e_cat = _quant_rows(cat, cat.shape[1], min_exp=-16, max_exp=16)       # (M,) per-request joint exp
                eq_l = e_cat.repeat_interleave(N)                                        # (T,)
                ek_l = e_cat[:, None].expand(M, nkv).contiguous()
                e3 = eq_l[:, None, None]
                kp_q = _round_clip(kp_p, e3, FTC.DYN_MAX_QUANT_MAG).view(M, N, nkv, hd)
                q_raw_i16[:, l, :, :hd] = _round_clip(qr_p, e3, FTC.DYN_MAX_QUANT_MAG)
                eqr_b[:, l] = (eq_l + FMC.SCALE_EXP_BIAS)[:, None]
                k_raw_i16[:, l, :, :hd] = _round_clip(kr_p, e3, FTC.DYN_MAX_QUANT_MAG)
                ekr_b[:, l] = (eq_l + FMC.SCALE_EXP_BIAS)[:, None]
            ek_b[:, l], ev_b[:, l] = ek_l + FMC.SCALE_EXP_BIAS, ev_l + FMC.SCALE_EXP_BIAS
            kfl = torch.zeros((M, n_pages * FTC.KV_PAGE_TOKS, nkv, hd_max), device=dev, dtype=i16)
            vfl = torch.zeros_like(kfl)
            nn_ = min(N, n_pages * FTC.KV_PAGE_TOKS)
            kfl[:, :nn_, :, :hd] = kp_q.reshape(M, N, nkv, hd)[:, :nn_]
            vfl[:, :nn_, :, :hd] = vp_q[:, :nn_]
            k_pages[:, :, l] = kfl.view(M, n_pages, FTC.KV_PAGE_TOKS, nkv, hd_max).permute(0, 1, 3, 2, 4)
            v_pages[:, :, l] = vfl.view(M, n_pages, FTC.KV_PAGE_TOKS, nkv, hd_max).permute(0, 1, 3, 2, 4)
            # ---- FFN: x_mlp and the slot-indexed intermediates of the engine-chosen experts
            xm = _cat(_lay("x_mlp", l), d)
            if xm is None:
                xm = _rms64(_cat(_lay("h_mid", l), d), _t(W["post_norm"], dev))
            xm_b = xm.to(torch.bfloat16)
            lmeta = mc.layer_meta[l]
            frs = [((r.ffn[l] if r.ffn is not None else None) or {}) for r in recs]
            a_slots = torch.zeros((T, N_SLOTS, skm * kt), device=dev, dtype=i16)
            ea_slots = torch.full((T, N_SLOTS), 88, device=dev, dtype=i64)
            if lmeta["is_moe"]:
                k_ = int(lmeta["top_k"])
                ids_t = torch.full((T, k_), -1, device=dev, dtype=i64)
                for m, fr in enumerate(frs):
                    if fr.get("ids") is None:
                        raise ValueError(f"layer {l}: MoE layer without engine expert ids")
                    x = _t(np.asarray(fr["ids"], dtype=np.int64), dev, i64)[:n_exec[m], :k_]
                    ids_t[m * N:m * N + x.shape[0], :x.shape[1]] = x
                ids_s, order = torch.sort(torch.where(ids_t < 0, torch.full_like(ids_t, 1 << 30), ids_t), dim=1)
                ids_s = torch.where(ids_s >= (1 << 30), torch.full_like(ids_s, -1), ids_s)
                ids_s = torch.where(valid_f[:, None], ids_s, torch.full_like(ids_s, -1))
                if full:
                    ffn_ids_out[l] = ids_s[:n_exec[0]].cpu().numpy()
                ffe = int(lmeta["d_ffe"])
                if all(fr.get("a_routed") is not None for fr in frs):
                    a_in = _cat(lambda r, _l=l: r.ffn[_l]["a_routed"]).view(T, -1, ffe)[:, :k_]
                    a_r = torch.gather(a_in, 1, order[:, :, None].expand(-1, -1, ffe))
                else:
                    from .unified_weights import gelu_or_act
                    # group (token, slot) assignments by expert with TWO host syncs per layer (not one per expert);
                    # within an expert the rows keep ascending (t, slot) order, i.e. the exact fixed-shape GEMM blocks
                    # of a per-expert `nonzero` -- bit-identical results
                    a_flat = torch.zeros((T * k_, ffe), device=dev)
                    ids_flat = ids_s.reshape(-1)
                    pos = torch.nonzero(ids_flat >= 0).squeeze(1)
                    e_of = ids_flat[pos]
                    srt = torch.argsort(e_of, stable=True)
                    pos_s, e_s = pos[srt], e_of[srt]
                    uq, cnt = torch.unique_consecutive(e_s, return_counts=True)
                    off = 0
                    for e, c in zip(uq.tolist(), cnt.tolist()):
                        p_e = pos_s[off:off + c]
                        off += c
                        rows = torch.div(p_e, k_, rounding_mode="floor")
                        G = _lin(xm_b[rows], W["eg"][e][:ffe],
                                 None if W.get("egb") is None else W["egb"][e][:ffe], rows=FIXED_ROWS_EXPERT).float()
                        U = _lin(xm_b[rows], W["eu"][e][:ffe],
                                 None if W.get("eub") is None else W["eub"][e][:ffe], rows=FIXED_ROWS_EXPERT).float()
                        a_flat[p_e] = gelu_or_act(G, U, W.get("act", FMC.ACT_SWIGLU))
                    a_r = a_flat.view(T, k_, ffe)
                qa, ea = _quant_rows(a_r.reshape(T * k_, ffe), skm * kt)
                vk = (ids_s >= 0).reshape(-1)
                qa = torch.where(vk[:, None], qa, torch.zeros_like(qa))
                ea = torch.where(vk, ea + FMC.SCALE_EXP_BIAS, torch.full_like(ea, 88))
                a_slots[:, :k_] = qa.view(T, k_, skm * kt)
                ea_slots[:, :k_] = ea.view(T, k_)
            if lmeta["has_shared"]:
                ffs = int(lmeta["d_ffs"])
                if all(fr.get("a_shared") is not None for fr in frs):
                    a_s = _cat(lambda r, _l=l: r.ffn[_l]["a_shared"], ffs)
                else:
                    from .unified_weights import gelu_or_act
                    a_s = gelu_or_act(_lin(xm_b, W["sg"][:ffs]).float(),
                                      _lin(xm_b, W["su"][:ffs]).float(),
                                      W.get("act", FMC.ACT_SWIGLU) if lmeta["is_moe"] else FMC.ACT_SWIGLU)
                qa, ea = _quant_rows(a_s, skm * kt)
                on = valid_f.clone()
                for m in range(M):
                    if cheat[m].get("zero_shared"):
                        on[m * N:(m + 1) * N] = False
                a_slots[:, FMC.MOE_SHARED_SLOT] = torch.where(on[:, None], qa, torch.zeros_like(qa))
                ea_slots[:, FMC.MOE_SHARED_SLOT] = torch.where(on, ea + FMC.SCALE_EXP_BIAS, torch.full_like(ea, 88))
            uni_ea[:, l] = ea_slots
            hasher.ffn_layer(l, a_slots, ea_slots)
            if full:
                uni_a_q[:, l] = a_slots
                ex_in = int(mc.norm_ex_biased[2 * l]) - FMC.SCALE_EXP_BIAS
                ex_post = int(mc.norm_ex_biased[2 * l + 1]) - FMC.SCALE_EXP_BIAS
                x_attn_i16[:, l, :d] = _round_clip(xa, ex_in, FMC.MAX_QUANT_MAG)
                x_mlp_i16[:, l, :d] = _round_clip(xm, ex_post, FMC.MAX_QUANT_MAG)
                x_mlp_f[:, l] = xm
                q_post_i16[:, l, :, :hd] = _round_clip(qp_p, eq_l[:, None, None], FMC.MAX_QUANT_MAG)
                q_raw_f[:, l] = qr_p.reshape(T, nq * hd)
                k_raw_f[:, l] = kr_p.reshape(T, nkv * hd)
                v_raw_f[:, l] = vr2.reshape(T, nkv * hd)
                op_g = _cat(_lay("o_proj", l), d)
                if op_g is not None:
                    o_proj_f[:, l] = op_g
                else:
                    o_in = _cat(_lay("o_attn", l), nq * hd)
                    if is_mla:
                        o_in = o_in.view(T, nq, hd)[..., :vh].reshape(T, nq * vh)
                    o_proj_f[:, l] = _lin(o_in.to(torch.bfloat16), W["wo"], W.get("bo")).float()

        # ------------------------------------------------------------------ 3. x_final + emitted-token logits
        ex_fin = int(mc.norm_ex_biased[2 * L]) - FMC.SCALE_EXP_BIAS
        e_lm = g.e_lm_biased - FMC.SCALE_EXP_BIAS
        xf_all = None
        if any(r.x_final is None for r in recs):
            xf_all = _rms64(hL, _t(weights.final_norm, dev))
        x_final = []
        gen_meta = []
        rows_lm, rows_xf = [], []
        for m, r in enumerate(recs):
            xfi = torch.zeros((n_gs[m], kt), device=dev, dtype=i16)
            if n_gen[m] > 0:
                if r.x_final is not None:
                    xf = _t(r.x_final, dev).float()[n_prompt[m] - 1:n_prompt[m] - 1 + n_gen[m], :d]
                else:
                    xf = xf_all[m * N + n_prompt[m] - 1:m * N + n_prompt[m] - 1 + n_gen[m]]
                xfi[:n_gen[m], :d] = _round_clip(xf, ex_fin, FMC.MAX_QUANT_MAG)
                if r.gen_logits is None:
                    rows_lm.extend(gens[m])
                    rows_xf.append(xf)
            else:
                h_last = hL[m * N + n_prompt[m] - 1:m * N + n_prompt[m]].double().cpu().numpy()
                rms_last = np.sqrt(np.mean(h_last ** 2, axis=-1, keepdims=True) + EPS)
                fn = mc.norm_gamma_main[2 * L, :d].astype(np.float64) / (math.sqrt(float(d)) * math.ldexp(1.0, ex_fin - 3))
                xf0 = np.clip(np.rint((h_last / rms_last) * fn[None, :] * math.ldexp(1.0, ex_fin)),
                              -FMC.MAX_QUANT_MAG, FMC.MAX_QUANT_MAG).astype(np.int64)[0]
                xfi[0, :d] = _t(xf0.astype(np.int16), dev)
                gen_meta.append((m, np.array([n_prompt[m]], dtype=np.int64), np.array([0], dtype=np.int64),
                                 np.array([int((mc.lm_head_i16[0].astype(np.int64) @ xf0) // 1024)], dtype=np.int64)))
            x_final.append(xfi)
        gl_all = None
        if rows_lm:
            w_rows = weights.lm_rows(rows_lm)
            gl_all = _fixed_rows(lambda a, b: (a.float() * b.to(torch.bfloat16).float()).sum(dim=-1), w_rows,
                                 torch.cat(rows_xf, 0)).double().cpu().numpy()
        off = 0
        for m, r in enumerate(recs):
            if n_gen[m] > 0:
                if r.gen_logits is not None:
                    gl = np.asarray(r.gen_logits, dtype=np.float64)
                else:
                    gl = gl_all[off:off + n_gen[m]]
                    off += n_gen[m]
                gen_meta.append((m, np.arange(n_prompt[m], n_prompt[m] + n_gen[m], dtype=np.int64),
                                 np.asarray(gens[m], dtype=np.int64),
                                 np.rint(gl * math.ldexp(1.0, e_lm + ex_fin - 10)).astype(np.int64)))
        gen_meta.sort(key=lambda x: x[0])

    # ------------------------------------------------------------------ 4. leaf hashing + roots
    leaves = hasher.finish(h_in_i16, h_mid_i16, o_attn_i16, ehin_b, ehmid_b, eo_b, k_pages, v_pages, ek_b, ev_b,
                           k_raw_i16, ekr_b, q_raw_i16, eqr_b, lse_q8, gen_meta)
    if root_only:
        if on_gpu:
            from .pagestore_bridge import _batched_sparse_6region_roots_gpu
            roots = _batched_sparse_6region_roots_gpu(Bk, Bk.xp, env.trace_tree_depth, *(leaves[k] for k in REGIONS))
            return list(zip(roots, seeds))
        out = []
        for m in range(M):
            tree = P2M.Poseidon2Tree.build(_assemble({k: leaves[k][m] for k in REGIONS}, quarter, half_q, np),
                                           depth=env.trace_tree_depth, B=B)
            out.append((tuple(int(x) for x in tree.root), seeds[m]))
        return out
    xp = Bk.xp if on_gpu else np
    tree = P2M.Poseidon2Tree.build(_to_np(_assemble({k: leaves[k][0] for k in REGIONS}, quarter, half_q, xp)),
                                   depth=env.trace_tree_depth, B=B)
    ne = n_exec[0]
    cpu = lambda x: x[:ne].detach().cpu().numpy()  # noqa: E731
    sl = leaves["salts"]
    rec0 = recs[0]
    _m, gsteps, gtoks, gq8 = gen_meta[0]
    tr = FTC.FullTraceCommitment(
        env=env, n_exec=ne, n_prompt=n_prompt[0], n_gen=n_gen[0], n_layers=L, n_q_heads=nq, n_kv_heads=nkv,
        s_k_down=skm, salt_seed=seeds[0],
        h_in_i16=cpu(h_in_i16), h_mid_i16=cpu(h_mid_i16), o_attn_i16=cpu(o_attn_i16), ehin_b=cpu(ehin_b),
        ehmid_b=cpu(ehmid_b), eo_b=cpu(eo_b), state_salts=sl["st"][0].reshape(ne, L + 1, 4),
        x_attn_i16=cpu(x_attn_i16), x_mlp_i16=cpu(x_mlp_i16), q_raw_i16=cpu(q_raw_i16), eqr_b=cpu(eqr_b),
        k_raw_i16=cpu(k_raw_i16), ekr_b=cpu(ekr_b), q_raw_f32=cpu(q_raw_f), k_raw_f32=cpu(k_raw_f),
        v_raw_f32=cpu(v_raw_f), o_proj_f32=cpu(o_proj_f), x_final_i16=x_final[0].detach().cpu().numpy(),
        k_pages_i16=k_pages[0].detach().cpu().numpy(), v_pages_i16=v_pages[0].detach().cpu().numpy(),
        ek_b=ek_b[0].detach().cpu().numpy(), ev_b=ev_b[0].detach().cpu().numpy(),
        kv_salts=sl["kv"][0].reshape(n_pages, L, nkv, 4), kraw_salts=sl["kr"][0].reshape(ne, L, nkv, 4),
        q_post_i16=cpu(q_post_i16), lse_q8=cpu(lse_q8), qlse_salts=sl["ql"][0].reshape(ne, L, nq, 4),
        gen_steps=gsteps, gen_toks=gtoks, gen_logits_q8=gq8, gen_salts=sl["gn"][0], tree=tree,
    )
    tr.uni_a_q = cpu(uni_a_q)
    tr.uni_ea_b = cpu(uni_ea)
    tr.uni_a_salts = sl["am"][0].reshape(ne, L, N_SLOTS, skm, 4)
    tr.x_mlp_f32 = cpu(x_mlp_f)
    tr.ffn_ids = ffn_ids_out
    tr.ffn_cheat = rec0.ffn_cheat
    tr.mc_ref = mc
    tr.lse_log2_layers = [bool(x[0]) for x in lse_conv]
    tr.moe_rec = _LazyRec(tr)
    return [tr]


REGIONS = ("st", "am", "kv", "kr", "ql", "gn")


def _to_np(a):
    return a.get() if hasattr(a, "get") else np.asarray(a)


def _assemble(leaves: dict, quarter: int, half_q: int, xp):
    out = xp.zeros((4 * quarter, 4), dtype=xp.uint64)
    out[:leaves["st"].shape[0]] = leaves["st"]
    out[quarter:quarter + leaves["am"].shape[0]] = leaves["am"]
    out[2 * quarter:2 * quarter + leaves["kv"].shape[0]] = leaves["kv"]
    out[2 * quarter + half_q:2 * quarter + half_q + leaves["kr"].shape[0]] = leaves["kr"]
    out[3 * quarter:3 * quarter + leaves["ql"].shape[0]] = leaves["ql"]
    out[3 * quarter + half_q:3 * quarter + half_q + leaves["gn"].shape[0]] = leaves["gn"]
    return out


_PREFIX_STATE_CACHE: dict = {}


def _const_prefix_state(dom: int, n_data_blocks: int) -> np.ndarray:
    """Poseidon2 sponge state (12,) after absorbing `n_data_blocks` blocks of the packed all-zero `int16` word
    (`pack4_i15(0, 0, 0, 0)`) under `(dom, TAG_SPONGE)` -- the common prefix of every leaf whose data part is zero."""
    from ..backend import field as F
    from ..backend import poseidon2 as PS
    key = (int(dom), int(n_data_blocks))
    hit = _PREFIX_STATE_CACHE.get(key)
    if hit is not None:
        return hit
    z = np.uint64(int(P2M.pack4_i15(np.zeros(4, dtype=np.int64))[0]) % FMC.P)
    st = np.zeros((12, 1), dtype=np.uint64)
    st[10, 0] = np.uint64(int(dom) % FMC.P)
    st[11, 0] = np.uint64(P2M.TAG_SPONGE)
    blk = np.full((8, 1), z, dtype=np.uint64)
    for _ in range(int(n_data_blocks)):
        st[:8] = F.CPU.add(st[:8], blk)
        st = np.asarray(F.CPU.tonumpy(PS.permute(F.CPU.asarray(st), F.CPU, trace=False)), dtype=np.uint64)
    _PREFIX_STATE_CACHE[key] = st[:, 0].copy()
    return _PREFIX_STATE_CACHE[key]


def _sponge_zero_data_leaves_gpu(Bk, xp, tail_words_d, dom: int, n_data_blocks: int):
    """Bit-identical digests of leaves whose data blocks are all zero: start from the cached constant-prefix state and
    absorb only the 2 trailing metadata / salt blocks (`tail_words_d` is `(N, 16)`)."""
    from ..backend import poseidon2 as PS
    n = int(tail_words_d.shape[0])
    if n == 0:
        return xp.zeros((0, 4), dtype=xp.uint64)
    st = xp.repeat(xp.asarray(_const_prefix_state(dom, n_data_blocks), dtype=xp.uint64)[:, None], n, axis=1)
    tw = xp.ascontiguousarray(tail_words_d.T) % xp.uint64(FMC.P)
    for b in range(2):
        st[:8] = Bk.add(st[:8], tw[8 * b:8 * b + 8])
        st = PS.permute(xp.ascontiguousarray(st), Bk, trace=False)
    return xp.ascontiguousarray(st[:4].T)


class _LeafHasher:
    """Seed-derived salts + Poseidon2 sponges of every leaf of the 6 trace regions for `M` padded requests.
    GPU: cupy packing, constant-prefix shortcut for all-zero data leaves, FFN leaves hashed per layer (bounded VRAM).
    CPU: the reference numpy encoders (`FTC.encode_*_leaf_words_batch`)."""

    def __init__(self, env, Bk, on_gpu, seeds, n_exec, n_gs, L, nq, nkv, N):
        self.env, self.Bk, self.on_gpu, self.seeds = env, Bk, on_gpu, seeds
        self.n_exec, self.n_gs, self.L, self.nq, self.nkv, self.N = n_exec, n_gs, L, nq, nkv, N
        self.M = len(seeds)
        menv = env.menv
        self.kt, self.hd_max, self.skm = menv.k_tile, menv.head_dim_max, menv.s_k_max
        self.n_pages = env.n_kv_pages_max
        self.quarter = 1 << (env.trace_tree_depth - 2)
        self.n_vw = menv.n_vec_data_blocks * P2M.WORDS_PER_PERM
        skm = self.skm
        cnt = {"st": [ne * (L + 1) for ne in n_exec], "am": [ne * L * N_SLOTS * skm for ne in n_exec],
               "kv": [self.n_pages * L * nkv] * self.M, "kr": [ne * L * nkv for ne in n_exec],
               "ql": [ne * L * nq for ne in n_exec], "gn": list(n_gs)}
        doms = {"st": FTC.DOM_TR_STATE, "am": FTC.DOM_TR_MLP, "kv": FTC.DOM_TR_KV, "kr": FTC.DOM_TR_KRAW,
                "ql": FTC.DOM_TR_LSE, "gn": FTC.DOM_TR_GEN}
        self.cnt = cnt
        self.salts = {k: [FTC.derive_salts_fp4(seeds[m], doms[k], cnt[k][m], B=Bk, return_dev=on_gpu)
                          for m in range(self.M)] for k in REGIONS}
        xp = Bk.xp if on_gpu else np
        self.xp = xp
        self.am = [xp.zeros((cnt["am"][m], 4), dtype=xp.uint64) for m in range(self.M)]
        if on_gpu:
            self.am_salts_cat = xp.concatenate(self.salts["am"], axis=0)
            self.am_off = np.concatenate([[0], np.cumsum(cnt["am"])]).astype(np.int64)

    # ---------------- FFN leaves (per layer, called inside the layer loop)
    def ffn_layer(self, l: int, a_slots, ea_slots):
        torch = _torch()
        L, N, M, skm, kt = self.L, self.N, self.M, self.skm, self.kt
        q = self.quarter
        if not self.on_gpu:
            a_np = a_slots.detach().cpu().numpy().reshape(M, N, N_SLOTS, skm, kt)
            ea_np = ea_slots.detach().cpu().numpy().reshape(M, N, N_SLOTS)
            for m in range(M):
                ne = self.n_exec[m]
                t_, j_, c_ = (x.reshape(-1) for x in np.meshgrid(np.arange(ne), np.arange(N_SLOTS), np.arange(skm),
                                                                 indexing="ij"))
                flat = ((t_ * L + l) * N_SLOTS + j_) * skm + c_
                w = FTC.encode_amlp_leaf_words_batch(self.env, q + flat, t_, np.full_like(t_, l), c_, a_np[m, t_, j_, c_],
                                                     ea_np[m, t_, j_], skm, self.salts["am"][m][flat], slot_ids=j_)
                self.am[m][flat] = P2M.sponge_hash_batch(w, domain=FTC.DOM_TR_MLP, B=self.Bk)
            return
        from .pagestore_bridge import _pack4_into_cupy
        xp, Bk = self.xp, self.Bk
        if not hasattr(self, "_ffn_idx"):
            # layer-independent index plan over the valid rows (m, t < n_exec[m], j, c), m-major (built once per batch)
            mm = np.concatenate([np.full(self.n_exec[m], m, dtype=np.int64) for m in range(M)])
            tt = np.concatenate([np.arange(self.n_exec[m], dtype=np.int64) for m in range(M)])
            R = len(mm)
            m_ = xp.asarray(np.repeat(mm, N_SLOTS * skm))
            t_ = xp.asarray(np.repeat(tt, N_SLOTS * skm))
            j_ = xp.tile(xp.repeat(xp.arange(N_SLOTS, dtype=xp.int64), skm), R)
            c_ = xp.tile(xp.arange(skm, dtype=xp.int64), R * N_SLOTS)
            base = (t_ * L * N_SLOTS + j_) * skm + c_                      # flat index minus the layer term
            tail0 = xp.zeros((int(base.shape[0]), 16), dtype=xp.uint64)
            tail0[:, 1] = t_.astype(xp.uint64)
            tail0[:, 3] = c_.astype(xp.uint64)
            tail0[:, 5] = xp.uint64(skm)
            tail0[:, 6] = j_.astype(xp.uint64)
            mh = np.repeat(mm, N_SLOTS * skm)
            self._ffn_idx = dict(
                base=base, src_row=((m_ * N + t_) * N_SLOTS + j_) * skm + c_, ea_row=(m_ * N + t_) * N_SLOTS + j_,
                goff=xp.asarray(self.am_off[:-1])[m_], tail0=tail0,
                per_m=[xp.asarray(np.nonzero(mh == m)[0]) for m in range(M)])
        ix = self._ffn_idx
        flat = ix["base"] + xp.int64(l * N_SLOTS * skm)
        src_row = ix["src_row"]
        ea_f = xp.from_dlpack(ea_slots.contiguous()).astype(xp.uint64).reshape(-1)
        tail = ix["tail0"].copy()
        tail[:, 0] = xp.uint64(q) + flat.astype(xp.uint64)
        tail[:, 2] = xp.uint64(l)
        tail[:, 4] = ea_f[ix["ea_row"]]
        tail[:, 8:12] = self.am_salts_cat[ix["goff"] + flat]
        rows_all = a_slots.reshape(-1, kt)
        nzr = xp.from_dlpack((rows_all != 0).any(dim=1).contiguous())[src_row]
        nz_i, z_i = xp.nonzero(nzr)[0], xp.nonzero(~nzr)[0]
        dig = xp.zeros((int(flat.shape[0]), 4), dtype=xp.uint64)
        n_amlp = self.env.n_amlp_blocks * 8
        if int(nz_i.shape[0]):
            aw = xp.zeros((int(nz_i.shape[0]), n_amlp), dtype=xp.uint64)
            _pack4_into_cupy(xp, rows_all.index_select(0, torch.from_dlpack(src_row[nz_i])), aw, 0)
            aw[:, self.n_vw:self.n_vw + 16] = tail[nz_i]
            _view_into(xp, dig, nz_i, Bk, aw)
            del aw
        if int(z_i.shape[0]):
            dig[z_i] = _sponge_zero_data_leaves_gpu(Bk, xp, tail[z_i], FTC.DOM_TR_MLP, self.n_vw // 8)
        for m in range(M):
            sel = ix["per_m"][m]
            self.am[m][flat[sel]] = dig[sel]

    # ---------------- all other regions
    def finish(self, h_in_i16, h_mid_i16, o_attn_i16, ehin_b, ehmid_b, eo_b, k_pages, v_pages, ek_b, ev_b,
               k_raw_i16, ekr_b, q_raw_i16, eqr_b, lse_q8, gen_meta) -> dict:
        torch = _torch()
        env, L, N, M, nq, nkv = self.env, self.L, self.N, self.M, self.nq, self.nkv
        kt, hd_max, q = self.kt, self.hd_max, self.quarter
        half_q = q // 2
        n_pages = self.n_pages
        xp, Bk = self.xp, self.Bk
        out = {k: [None] * M for k in REGIONS}
        out["am"] = self.am
        out["salts"] = {k: [_to_np(x) for x in v] for k, v in self.salts.items()}
        if not self.on_gpu:
            cpu = lambda x: x.detach().cpu().numpy()  # noqa: E731
            for m in range(M):
                ne = self.n_exec[m]
                sl = {k: out["salts"][k][m] for k in REGIONS}
                r0, r1 = m * N, m * N + ne
                n_st = ne * (L + 1)
                tt, ll = np.divmod(np.arange(n_st), L + 1)
                w = FTC.encode_state_leaf_words_batch(
                    env, np.arange(n_st), tt, ll, cpu(h_in_i16[r0:r1]).reshape(n_st, kt),
                    cpu(h_mid_i16[r0:r1]).reshape(n_st, kt), cpu(o_attn_i16[r0:r1]).reshape(n_st, kt),
                    cpu(ehin_b[r0:r1]).reshape(-1), cpu(ehmid_b[r0:r1]).reshape(-1), cpu(eo_b[r0:r1]).reshape(-1),
                    ne, L, sl["st"])
                out["st"][m] = P2M.sponge_hash_batch(w, domain=FTC.DOM_TR_STATE, B=Bk)
                n_kv = n_pages * L * nkv
                pp, rem = np.divmod(np.arange(n_kv), L * nkv)
                lk, hk = np.divmod(rem, nkv)
                w = FTC.encode_kv_page_words_batch(
                    env, 2 * q + np.arange(n_kv), pp, lk, hk, cpu(k_pages[m]).reshape(n_kv, FTC.KV_PAGE_TOKS, hd_max),
                    cpu(v_pages[m]).reshape(n_kv, FTC.KV_PAGE_TOKS, hd_max), np.tile(cpu(ek_b[m]).reshape(-1), n_pages),
                    np.tile(cpu(ev_b[m]).reshape(-1), n_pages), sl["kv"])
                out["kv"][m] = P2M.sponge_hash_batch(w, domain=FTC.DOM_TR_KV, B=Bk)
                n_kr = ne * L * nkv
                tr_, rem = np.divmod(np.arange(n_kr), L * nkv)
                lr, hr = np.divmod(rem, nkv)
                w = FTC.encode_kraw_leaf_words_batch(env, 2 * q + half_q + np.arange(n_kr), tr_, lr, hr,
                                                     cpu(k_raw_i16[r0:r1]).reshape(n_kr, hd_max),
                                                     cpu(ekr_b[r0:r1]).reshape(-1), sl["kr"])
                out["kr"][m] = P2M.sponge_hash_batch(w, domain=FTC.DOM_TR_KRAW, B=Bk)
                n_ql = ne * L * nq
                tq, rem = np.divmod(np.arange(n_ql), L * nq)
                lq, hq = np.divmod(rem, nq)
                w = FTC.encode_qlse_leaf_words_batch(env, 3 * q + np.arange(n_ql), tq, lq, hq,
                                                     cpu(q_raw_i16[r0:r1]).reshape(n_ql, hd_max),
                                                     cpu(eqr_b[r0:r1]).reshape(-1), cpu(lse_q8[r0:r1]).reshape(-1), sl["ql"])
                out["ql"][m] = P2M.sponge_hash_batch(w, domain=FTC.DOM_TR_LSE, B=Bk)
                _mm, gsteps, gtoks, gq8 = gen_meta[m]
                gidx = np.arange(self.n_gs[m])
                w = FTC.encode_gen_leaf_words_batch(3 * q + half_q + gidx, gidx, gsteps, gtoks, gq8, sl["gn"])
                out["gn"][m] = P2M.sponge_hash_batch(w, domain=FTC.DOM_TR_GEN, B=Bk)
            return out

        from .pagestore_bridge import _pack4_into_cupy
        P = FMC.P
        n_vw = self.n_vw

        def _sponge(words_d, dom, n):
            o = xp.zeros((n, 4), dtype=xp.uint64)
            if n:
                Bk.p2_sponge_into_dev(words_d, *_p2c(), dom, P2M.TAG_SPONGE, o)
            return o

        def _split(dig, counts):
            res, o = [], 0
            for c in counts:
                res.append(dig[o:o + c])
                o += c
            return res

        def _u64(t):
            return xp.from_dlpack(t.contiguous()).astype(xp.uint64)

        # valid token rows (m-major)
        vt = np.concatenate([m * N + np.arange(self.n_exec[m]) for m in range(M)])
        vt_t = torch.as_tensor(vt, device=h_in_i16.device)
        m_tok = np.concatenate([np.full(self.n_exec[m], m) for m in range(M)])
        t_tok = np.concatenate([np.arange(self.n_exec[m]) for m in range(M)])
        # (0, 0) State
        R = len(vt)
        n_st = R * (L + 1)
        sw = xp.zeros((n_st, env.n_state_blocks * 8), dtype=xp.uint64)
        _pack4_into_cupy(xp, h_in_i16.index_select(0, vt_t).reshape(n_st, kt), sw, 0)
        _pack4_into_cupy(xp, h_mid_i16.index_select(0, vt_t).reshape(n_st, kt), sw, n_vw)
        _pack4_into_cupy(xp, o_attn_i16.index_select(0, vt_t).reshape(n_st, kt), sw, 2 * n_vw)
        b0 = 3 * n_vw
        t_r = xp.asarray(np.repeat(t_tok, L + 1))
        l_r = xp.asarray(np.tile(np.arange(L + 1), R))
        ne_r = xp.asarray(np.repeat(np.asarray(self.n_exec)[m_tok], L + 1))
        sw[:, b0 + 0] = (t_r * (L + 1) + l_r).astype(xp.uint64)
        sw[:, b0 + 1] = t_r.astype(xp.uint64)
        sw[:, b0 + 2] = l_r.astype(xp.uint64)
        sw[:, b0 + 3] = _u64(ehin_b.index_select(0, vt_t).reshape(-1))
        sw[:, b0 + 4] = _u64(ehmid_b.index_select(0, vt_t).reshape(-1))
        sw[:, b0 + 5] = _u64(eo_b.index_select(0, vt_t).reshape(-1))
        sw[:, b0 + 6] = ne_r.astype(xp.uint64)
        sw[:, b0 + 7] = xp.uint64(L)
        sw[:, b0 + 8:b0 + 12] = xp.concatenate(self.salts["st"], axis=0)
        out["st"] = _split(_sponge(sw, FTC.DOM_TR_STATE, n_st), self.cnt["st"])
        del sw
        # (1, 0) lower: KV pages (M * n_pages * L * nkv; all-zero pages via the constant-prefix shortcut)
        n_kw = env.n_kv_page_words
        n_kv1 = n_pages * L * nkv
        kv_idx = xp.tile(xp.arange(n_kv1, dtype=xp.uint64), M)
        kv_pl = kv_idx // xp.uint64(nkv)
        kv_inter = torch.cat([k_pages.reshape(M * n_kv1, FTC.KV_PAGE_TOKS, hd_max),
                              v_pages.reshape(M * n_kv1, FTC.KV_PAGE_TOKS, hd_max)], dim=2).reshape(M * n_kv1, -1)
        kt_ = xp.zeros((M * n_kv1, 16), dtype=xp.uint64)
        kt_[:, 0] = xp.uint64(2 * q) + kv_idx
        kt_[:, 1] = kv_pl // xp.uint64(L)
        kt_[:, 2] = kv_pl % xp.uint64(L)
        kt_[:, 3] = kv_idx % xp.uint64(nkv)
        ekb = _u64(ek_b.reshape(M, L * nkv))
        evb = _u64(ev_b.reshape(M, L * nkv))
        kt_[:, 4] = xp.tile(ekb, (1, n_pages)).reshape(-1)
        kt_[:, 5] = xp.tile(evb, (1, n_pages)).reshape(-1)
        kt_[:, 8:12] = xp.concatenate(self.salts["kv"], axis=0)
        kvd = xp.zeros((M * n_kv1, 4), dtype=xp.uint64)
        knz = xp.from_dlpack((kv_inter != 0).any(dim=1).contiguous())
        knz_i, kz_i = xp.nonzero(knz)[0], xp.nonzero(~knz)[0]
        if int(knz_i.shape[0]):
            kw = xp.zeros((int(knz_i.shape[0]), env.n_kv_page_blocks * 8), dtype=xp.uint64)
            _pack4_into_cupy(xp, kv_inter.index_select(0, torch.from_dlpack(knz_i)), kw, 0)
            kw[:, n_kw:n_kw + 16] = kt_[knz_i]
            kvd[knz_i] = _sponge(kw, FTC.DOM_TR_KV, int(knz_i.shape[0]))
            del kw
        if int(kz_i.shape[0]):
            kvd[kz_i] = _sponge_zero_data_leaves_gpu(Bk, xp, kt_[kz_i], FTC.DOM_TR_KV, n_kw // 8)
        out["kv"] = _split(kvd, self.cnt["kv"])
        # (1, 0) upper K_RAW and (1, 1) lower Q_LSE
        n_hw, hd_pad = env.n_hd_words, env.n_hd_pad
        for nm, heads, base, arr, eb, dom, nblk in (
                ("kr", nkv, 2 * q + half_q, k_raw_i16, ekr_b, FTC.DOM_TR_KRAW, env.n_kraw_blocks),
                ("ql", nq, 3 * q, q_raw_i16, eqr_b, FTC.DOM_TR_LSE, env.n_qlse_blocks)):
            n_x = R * L * heads
            loc = xp.asarray(np.concatenate([np.arange(self.n_exec[m] * L * heads) for m in range(M)]).astype(np.uint64))
            tl = loc // xp.uint64(heads)
            pad = torch.zeros((n_x, hd_pad), device=arr.device, dtype=torch.int16)
            pad[:, :hd_max] = arr.index_select(0, vt_t).reshape(n_x, hd_max)
            w = xp.zeros((n_x, nblk * 8), dtype=xp.uint64)
            _pack4_into_cupy(xp, pad, w, 0)
            w[:, n_hw + 0] = xp.uint64(base) + loc
            w[:, n_hw + 1] = tl // xp.uint64(L)
            w[:, n_hw + 2] = tl % xp.uint64(L)
            w[:, n_hw + 3] = loc % xp.uint64(heads)
            w[:, n_hw + 4] = _u64(eb.index_select(0, vt_t).reshape(-1))
            if nm == "ql":
                w[:, n_hw + 5] = xp.from_dlpack((lse_q8.index_select(0, vt_t).reshape(-1) + FTC.LSE_Q8_BIAS).contiguous()
                                                ).astype(xp.uint64) % xp.uint64(P)
            w[:, n_hw + 8:n_hw + 12] = xp.concatenate(self.salts[nm], axis=0)
            out[nm] = _split(_sponge(w, dom, n_x), self.cnt[nm])
            del w
        # (1, 1) upper Gen
        gws = []
        for m in range(M):
            _mm, gsteps, gtoks, gq8 = gen_meta[m]
            gidx = np.arange(self.n_gs[m], dtype=np.int64)
            gws.append(FTC.encode_gen_leaf_words_batch(3 * q + half_q + gidx, gidx, gsteps, gtoks, gq8,
                                                       out["salts"]["gn"][m]))
        out["gn"] = _split(_sponge(xp.asarray(np.concatenate(gws, 0), dtype=xp.uint64), FTC.DOM_TR_GEN,
                                   int(sum(self.n_gs))), self.n_gs)
        return out


def _p2c():
    from ..backend import poseidon2 as PS
    return PS._RC_FLAT, PS._DIAG


def _view_into(xp, dig, idx, Bk, aw):
    """Sponge `aw` into a fresh buffer and scatter it to `dig[idx]` (p2_sponge_into_dev needs a contiguous target)."""
    o = xp.zeros((int(idx.shape[0]), 4), dtype=xp.uint64)
    Bk.p2_sponge_into_dev(aw, *_p2c(), FTC.DOM_TR_MLP, P2M.TAG_SPONGE, o)
    dig[idx] = o
    return o


def record_from_pagestore_rows(raw_u16, layout, mc: FMC.MoEModelCommitment, *, n_prompt: int, gen_tokens,
                               tokens=None, device: str | None = None, raw_dev=None) -> EngineRecord:
    """Engine record of one request from captured `PageStore` rows (`FULL_NO_KV`; vLLM's REAL residual stream,
    attention output, `softmax_lse`, routed `expert_ids` and -- for dense MLP layers when captured -- the exact
    down-projection input `a`).  Nothing captured is ever recomputed.  With `device="cuda"` the raw rows are uploaded
    ONCE and every bf16 / fp32 port is decoded on the device (zero host-side conversion)."""
    g = mc.geom
    L, d, hd, nq = g.n_layers, g.d_model, g.head_dim, g.n_q_heads
    is_mla = int(mc.cfg_vals["attn_kind"]) == 1
    vh = int(mc.cfg_vals["v_head_dim"]) if is_mla else hd
    gen = [int(t) for t in gen_tokens]
    n_exec = int(n_prompt) + max(0, len(gen) - 1)
    u16 = np.ascontiguousarray(np.asarray(raw_u16)[:n_exec])
    if u16.shape[0] < n_exec:
        raise ValueError("pagestore_token_count_insufficient")
    if int(layout.dims.n_layers) != L or int(layout.dims.d_model) != d:
        raise ValueError("capture layout does not match the committed model")
    if raw_dev is not None or (device is not None and str(device).startswith("cuda")):
        torch = _torch()
        ut = raw_dev[:n_exec] if raw_dev is not None else torch.from_numpy(u16.view(np.int16)).to(device)
        device = ut.device

        def _bf(kind, l):
            s = layout.slot(kind, l)
            return ut[:, s.offset:s.offset + s.width].view(torch.bfloat16).float()

        def _lse(l):
            s = layout.slot("lse", l)
            return ut[:, s.offset:s.offset + s.width].contiguous().view(torch.float32).reshape(n_exec, -1)[:, :nq]

        def _zeros(c):
            return torch.zeros((n_exec, c), device=device)
    else:
        def _bf(kind, l):
            s = layout.slot(kind, l)
            return (u16[:, s.offset:s.offset + s.width].astype(np.uint32) << np.uint32(16)).view(np.float32)

        def _lse(l):
            s = layout.slot("lse", l)
            return np.ascontiguousarray(u16[:, s.offset:s.offset + s.width]).view(np.float32).reshape(n_exec, -1)[:, :nq]

        def _zeros(c):
            return np.zeros((n_exec, c), dtype=np.float32)

    def _o(l):
        o = _bf("o", l)
        if not is_mla:
            return o[:, :nq * hd]
        if o.shape[1] < nq * vh:
            raise ValueError("captured MLA attention output narrower than n_q * v_head_dim")
        out = _zeros(nq * hd)
        for h in range(nq):
            out[:, h * hd:h * hd + vh] = o[:, h * vh:(h + 1) * vh]
        return out

    ffn = []
    for l in range(L):
        fr = {}
        if layout.has("expert_ids", l) and mc.layer_meta[l]["is_moe"]:
            s = layout.slot("expert_ids", l)
            fr["ids"] = np.asarray(u16[:, s.offset:s.offset + s.width], dtype=np.int64)
        if layout.has("a", l) and not mc.layer_meta[l]["is_moe"]:
            fr["a_shared"] = _bf("a", l)[:, :int(mc.layer_meta[l]["d_ffs"])]
        ffn.append(fr)
    has_q = all(layout.has("q", l) for l in range(L)) and not is_mla
    return EngineRecord(
        tokens=list(tokens) if tokens is not None else [], n_prompt=int(n_prompt), gen_tokens=gen,
        h_in=[_bf("h_in", l)[:, :d] for l in range(L)] + [_bf("h_L", L)[:, :d]],
        h_mid=[_bf("h_mid", l)[:, :d] for l in range(L)], o_attn=[_o(l) for l in range(L)],
        lse=[_lse(l) for l in range(L)], lse_maybe_log2=True,
        x_attn=[_bf("x_attn", l)[:, :d] for l in range(L)] if layout.has("x_attn", 0) else None,
        x_mlp=[_bf("x_mlp", l)[:, :d] for l in range(L)] if layout.has("x_mlp", 0) else None,
        q_post=[_bf("q", l)[:, :nq * hd] for l in range(L)] if has_q else None,
        ffn=ffn, x_final=_bf("x_f", L)[:, :d] if layout.has("x_f", L) else None,
    )


def record_from_reference(fwd: dict, mc: FMC.MoEModelCommitment, *, n_prompt: int, gen_tokens,
                          ffn_cheat: dict | None = None) -> EngineRecord:
    """Engine record of the reference / self-consistently degraded engine (`full_witness.unified_reference_forward`):
    EVERY tensor (incl. the degraded engine's own producer projections and slot intermediates) is the engine's."""
    L = mc.geom.n_layers
    gen = [int(t) for t in gen_tokens]
    n_gen = len(gen)
    xf = fwd["x_final"]
    gl = None
    if n_gen:
        xg = np.asarray(xf, dtype=np.float64)[n_prompt - 1:n_prompt - 1 + n_gen]
        gl = np.array([float(fwd["lm_head"][gen[i]] @ xg[i]) for i in range(n_gen)], dtype=np.float64)
    return EngineRecord(
        tokens=[], n_prompt=int(n_prompt), gen_tokens=gen, h_in=fwd["h_in"], h_mid=fwd["h_mid"],
        o_attn=fwd["o_attn"], lse=fwd["lse"], x_attn=fwd["x_attn"], x_mlp=fwd["x_mlp"], q_raw=fwd["q_raw"],
        k_raw=fwd["k_raw"], v_raw=fwd["v_raw"], q_post=[np.asarray(q).reshape(q.shape[0], -1) for q in fwd["q_post"]],
        k_post=[np.asarray(k).reshape(k.shape[0], -1) for k in fwd["k_post"]], o_proj=fwd["o_proj"],
        ffn=[fwd["ffn"][l] for l in range(L)], x_final=xf, gen_logits=gl, ffn_cheat=ffn_cheat)


class CommittedWeights:
    """Serving-weights view over the COMMITTED (dequantised) matrices of a `MoEModelCommitment` (reference engines and
    unit tests; the builder only touches what the record omits)."""

    def __init__(self, mc: FMC.MoEModelCommitment, device: str = "cpu"):
        self.mc, self.device = mc, device
        self.n_layers = mc.geom.n_layers
        self.final_norm = _t(mc.vec_values(FMC.VK_FINAL_NORM, mc.geom.n_layers)[:mc.geom.d_model], device)
        self.act_kind = FMC.ACT_SWIGLU

    def layer(self, li: int) -> dict:
        torch = _torch()
        mc, d = self.mc, self.mc.geom.d_model
        lm = mc.layer_meta[li]
        bf = lambda a: _t(np.asarray(a, dtype=np.float32), self.device, torch.bfloat16)  # noqa: E731
        Lw = {"in_norm": _t(mc.vec_values(FMC.VK_INPUT_LN, li)[:d], self.device, torch.float64),
              "post_norm": _t(mc.vec_values(FMC.VK_POST_LN, li)[:d], self.device, torch.float64),
              "act": int(lm["act_kind"])}
        if int(mc.cfg_vals["attn_kind"]) == 1:
            mm = mc.mla_matrices(li)
            nq, hd, vh = int(mc.cfg_vals["n_q_heads"]), int(mm["head_dim"]), int(mm["v"])
            M_ = {"kv_a": bf(mm["kv_a"][:, :d]), "kv_b": bf(mm["kv_b"][:, :mm["kv_lora"]]),
                  "kv_a_ln": _t(mc.vec_values(FMC.VK_KV_A_LN, li)[:mm["kv_lora"]], self.device, torch.float32)}
            if "q_a" in mm:
                M_.update(q_a=bf(mm["q_a"][:, :d]), q_b=bf(mm["q_b"][:, :mm["q_lora"]]),
                          q_a_ln=_t(mc.vec_values(FMC.VK_Q_A_LN, li)[:mm["q_lora"]], self.device, torch.float32))
            else:
                M_["q"] = bf(mm["q"][:, :d])
            Lw["mla"] = M_
            o = mm["o"]
            Lw["wo"] = bf(np.concatenate([o[:, h * hd:h * hd + vh] for h in range(nq)], axis=1))
            Lw["bo"] = None
        else:
            am = mc.attn_matrices(li)
            nq, nkv, hd = mc.geom.n_q_heads, mc.geom.n_kv_heads, mc.geom.head_dim
            unp = lambda W, h: W.reshape(h, hd, -1)[:, np.r_[0:hd:2, 1:hd:2], :].reshape(h * hd, -1)  # noqa: E731
            unv = lambda b, h: None if b is None else b.reshape(h, hd)[:, np.r_[0:hd:2, 1:hd:2]].reshape(-1)  # noqa: E731
            Lw.update(wq=bf(unp(am["q"], nq)[:, :d]), wk=bf(unp(am["k"], nkv)[:, :d]), wv=bf(am["v"][:, :d]),
                      wo=bf(am["o"][:, :nq * hd]))
            for k_, b_ in (("bq", unv(am["q_bias"], nq)), ("bk", unv(am["k_bias"], nkv)), ("bv", am["v_bias"]),
                           ("bo", am["o_bias"])):
                Lw[k_] = None if b_ is None else bf(b_)
            for k_, vk in (("q_norm", FMC.VK_Q_NORM), ("k_norm", FMC.VK_K_NORM)):
                v_ = mc.vec_values(vk, li)
                Lw[k_] = None if v_ is None else _t(np.asarray(v_[:hd]).reshape(-1)[np.r_[0:hd:2, 1:hd:2]],
                                                     self.device, torch.float32)
        if lm["has_shared"]:
            m = mc.expert_matrices(li, "shared")
            Lw["sg"], Lw["su"] = bf(m["gate"][:, :d]), bf(m["up"][:, :d])
        if lm["is_moe"]:
            E = int(lm["n_experts"])
            ms = [mc.expert_matrices(li, "routed", e) for e in range(E)]
            Lw["eg"] = torch.stack([bf(m["gate"][:, :d]) for m in ms])
            Lw["eu"] = torch.stack([bf(m["up"][:, :d]) for m in ms])
            hb = int(lm["has_bias"])
            Lw["egb"] = torch.stack([bf(m["gate"][:, d]) for m in ms]) if hb else None
            Lw["eub"] = torch.stack([bf(m["up"][:, d]) for m in ms]) if hb else None
        return Lw

    def lm_rows(self, tok_ids):
        torch = _torch()
        g = self.mc.geom
        lm = self.mc.lm_head_i16.astype(np.float64) * math.ldexp(1.0, -(g.e_lm_biased - FMC.SCALE_EXP_BIAS))
        return _t(lm[np.asarray(tok_ids, dtype=np.int64), :g.d_model].astype(np.float32), self.device, torch.bfloat16)


# =====================================================================================================================
# Router tie audit (all (t, l), receipts)
# =====================================================================================================================
def audit_router_ties(trace) -> dict:
    """Certified-box router reconciliation statistics over EVERY MoE `(t, l)` of a trace built from engine-chosen
    experts: how often the engine's top-k differs from the exact-integer certified top-k and was accepted only as a
    genuine rounding near-tie (any non-tie divergence raises)."""
    from ..circuit import llm_v3_moe as MOE
    mc = trace.mc_ref
    n_tot = n_tie = 0
    max_dl = max_ratio = 0.0
    sites = []
    for l in range(trace.n_layers):
        if trace.ffn_ids[l] is None or not mc.layer_meta[l]["is_moe"]:
            continue
        ex_post = int(mc.norm_ex_biased[2 * l + 1])
        for t in range(trace.n_exec):
            ids = [int(e) for e in trace.ffn_ids[l][t] if int(e) >= 0]
            info = MOE.router_reconcile_only(mc, l, trace.x_mlp_f32[t, l], ex_post, ids)
            n_tot += 1
            if info is not None:
                n_tie += 1
                max_dl = max(max_dl, float(info["max_delta_logit"]))
                max_ratio = max(max_ratio, float(info["delta_over_rad"]))
                if len(sites) < 64:
                    sites.append({"token": t, "layer": l, **info})
    return {"moe_sites": n_tot, "tie_reconciled_sites": n_tie,
            "tie_rate": (n_tie / n_tot) if n_tot else 0.0, "max_delta_logit": max_dl,
            "max_delta_over_rad": max_ratio, "examples": sites}


def trace_from_forward_tensors(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, *, n_prompt: int,
                               gen_tokens, h_in_f32, x_attn_f32, q_raw_f32, k_raw_f32, v_raw_f32, q_post_f32,
                               k_post_f32, o_attn_f32, lse_nat_f32, o_proj_f32, h_mid_f32, x_mlp_f32, a_mlp_f32,
                               x_final_gen_f32, gen_logits_f32, salt_seed: bytes | None = None, B=None,
                               **_unused_dense_observations):
    """Unified trace of a DENSE engine's per-layer forward tensors (HF half-split head layout; `a_mlp` is the
    down-projection input committed in the always-on dense slot).  `gate/up/down` observations are not part of the
    unified trace (the circuit re-derives them from the committed weights) and are ignored."""
    gen = [int(t) for t in gen_tokens]
    n_exec = int(np.asarray(h_in_f32[0]).shape[0])
    xg = np.asarray(x_final_gen_f32, dtype=np.float32)
    xf = np.zeros((n_exec, xg.shape[1] if xg.ndim == 2 else mc.geom.d_model), dtype=np.float32)
    if len(gen):
        xf[n_prompt - 1:n_prompt - 1 + len(gen)] = xg[:len(gen)]
    L = mc.geom.n_layers
    rec = EngineRecord(
        tokens=[], n_prompt=int(n_prompt), gen_tokens=gen, h_in=list(h_in_f32), h_mid=list(h_mid_f32),
        o_attn=list(o_attn_f32), lse=list(lse_nat_f32), x_attn=list(x_attn_f32), x_mlp=list(x_mlp_f32),
        q_raw=list(q_raw_f32), k_raw=list(k_raw_f32), v_raw=list(v_raw_f32),
        q_post=[np.asarray(q).reshape(np.asarray(q).shape[0], -1) for q in q_post_f32],
        k_post=[np.asarray(k).reshape(np.asarray(k).shape[0], -1) for k in k_post_f32], o_proj=list(o_proj_f32),
        ffn=[_dense_engine_ffn(mc, l, x_mlp_f32[l], a_mlp_f32[l]) for l in range(L)],
        x_final=xf, gen_logits=(np.asarray(gen_logits_f32, dtype=np.float64) if len(gen) else None))
    return build_unified_trace(env, mc, rec, CommittedWeights(mc), salt_seed=salt_seed, B=B)


def _dense_engine_ffn(mc: FMC.MoEModelCommitment, l: int, x_mlp, a_mlp) -> dict:
    """FFN record of a DENSE engine's layer claimed under `mc`: on an MoE layer of `mc` (cross-family impersonation)
    the claimed experts are the certified top-k of the engine's own post-norm input on the committed router, and the
    routed slot intermediates are re-derived from the committed experts by the trace builder."""
    meta = mc.layer_meta[l]
    if not meta["is_moe"]:
        return {"ids": None, "a_routed": None, "a_shared": a_mlp}
    from ..circuit import llm_v3_moe as MOE
    ex_post = int(mc.norm_ex_biased[2 * l + 1])
    xm = np.asarray(x_mlp, dtype=np.float64)
    ids = np.array([MOE.certified_topk_ids(mc, l, xm[t], ex_post) for t in range(xm.shape[0])], dtype=np.int64)
    return {"ids": ids, "a_routed": None, "a_shared": a_mlp if meta["has_shared"] else None}
