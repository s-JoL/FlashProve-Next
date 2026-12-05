# SPDX-License-Identifier: Apache-2.0
"""Production Bridge: `fpn_serve` Zero-Sync `PageStore` -> unified `FullTraceCommitment` (`trace_root`).

Eliminates any `witness_builder = None` placeholder between online `vLLM` serving
(`serve/fpn_serve/engines/vllm/capture_plugin.py`, `load_format="fpn_capture"`, `FULL_AND_PIECEWISE`
CUDA Graphs, native `vLLM` GPU sampler, `CaptureTier.FULL_NO_KV`) and offline `FPN2` proving
(`prover/fpn_prover/circuit/llm_v3.py`, the ONE unified Dense / Sparse-MoE / Sinks / MLA circuit).

Data flow:
  1. Online `vLLM` executes with zero `synchronize` calls and zero Python `LogitsProcessor` callbacks; each finished
     request yields a settled `RequestTraceHandle` in `PageStore` whose 16-token BLAKE2b hash chain is verified
     against `forwarded_token_ids` (`unpack_pagestore_raw_u16`).
  2. `unified_trace.record_from_pagestore_rows` reads the exact GPU-executed `bf16` port rows (residual stream,
     attention output, `softmax_lse`, routed `expert_ids`, dense-MLP `a`) -- nothing captured is recomputed.
  3. `build_unified_trace_from_pagestore` derives the projections the capture omits against the serving weights
     (`unified_weights`: vLLM-resident zero-copy or exact native checkpoint decode) and quantizes + hashes every leaf
     of the salted 4-quadrant Poseidon2 `trace_root` ONCE (`root_only=True` online: `(trace_root, salt_seed)` in ms;
     `root_only=False` offline: the bit-identical full commitment for the prover).
"""
from __future__ import annotations

import math
import os
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

import numpy as np

from . import full_model_commit as FMC
from . import full_trace_commit as FTC


def _bf16_u16_to_f32(u16_arr: np.ndarray) -> np.ndarray:
    """Exact IEEE bfloat16 u16 bit-pattern -> float32 (zero PyTorch dependency)."""
    return (np.asarray(u16_arr, dtype=np.uint32) << np.uint32(16)).view(np.float32)


@dataclass
class UnpackedPageStoreTrace:
    """Chain-verified raw captured rows of one request (`(T_cap, row_u16)` bf16 / fp32-pair bit patterns)."""
    forwarded_tokens: list[int]
    raw_u16_mat: np.ndarray
    raw_layout: object | None = None
    raw_u16_pinned_t: object | None = None


_PINNED_TLS = None
_PINNED_BATCH: dict = {}


def _get_tls_pinned_u16(n_rows: int, row_u16: int):
    global _PINNED_TLS
    import threading
    import torch
    if _PINNED_TLS is None:
        _PINNED_TLS = threading.local()
    buf = getattr(_PINNED_TLS, "pin_u16", None)
    if buf is None or buf.shape[0] < n_rows or buf.shape[1] != row_u16:
        cap = max(n_rows, 256)
        buf = torch.empty((cap, row_u16), dtype=torch.uint16, pin_memory=True)
        _PINNED_TLS.pin_u16 = buf
    return buf[:n_rows]


_COMMIT_STREAMS: dict = {}


def _commit_stream(device):
    """Process-wide dedicated (non-blocking) CUDA stream of the online root batcher on `device`."""
    import torch
    dev = torch.device(device)
    if dev.index is None:
        dev = torch.device("cuda", torch.cuda.current_device())
    st = _COMMIT_STREAMS.get(dev.index)
    if st is None:
        # default priority (measured: a high-priority commit stream starves the engine's capture settle and LOWERS
        # end-to-end throughput, the commit work being host / GIL bound rather than GPU bound)
        st = _COMMIT_STREAMS[dev.index] = torch.cuda.Stream(device=dev, priority=0)
    return st


def _get_batch_pinned_u16(n_rows: int, row_u16: int):
    """Process-wide grow-only pinned staging buffer of the online root batcher (batches are serialised by the
    caller's trace lock), so the commit thread never pays a fresh multi-GiB pinned allocation on the serving path."""
    import torch
    buf = _PINNED_BATCH.get(row_u16)
    if buf is None or buf.shape[0] < n_rows:
        cap = max(n_rows, 256, 0 if buf is None else 2 * buf.shape[0])
        buf = torch.empty((cap, row_u16), dtype=torch.uint16, pin_memory=True)
        _PINNED_BATCH[row_u16] = buf
    return buf[:n_rows]


def unpack_pagestore_raw_u16(
    handle,
    layout,
    forwarded_token_ids: Sequence[int],
    *,
    keep_numpy_copy: bool = True,
) -> UnpackedPageStoreTrace:
    """Verify the 16-token BLAKE2b page chain on `handle` and stage the raw `u16` rows (pinned host memory when CUDA
    is available)."""
    try:
        import torch
    except ModuleNotFoundError as exc:
        if exc.name != "torch":
            raise
        torch = None
    tok_list = [int(t) for t in forwarded_token_ids]
    n_tot = len(tok_list)
    if torch is not None and torch.cuda.is_available():
        pin_t = _get_tls_pinned_u16(max(1, n_tot), layout.row_u16)
        pin_np = pin_t.numpy()
        off = 0
        for _bh, n_tok, raw_bytes in handle.iter_verified_page_views(tok_list):
            pin_np[off:off + n_tok] = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(n_tok, layout.row_u16)
            off += n_tok
        if off == 0:
            raise ValueError("RequestTraceHandle contains 0 captured rows")
        u16_mat = pin_np[:off].copy() if keep_numpy_copy else pin_np[:off]
        return UnpackedPageStoreTrace(forwarded_tokens=tok_list, raw_u16_mat=u16_mat, raw_layout=layout,
                                      raw_u16_pinned_t=pin_t[:off])
    row_chunks: list[np.ndarray] = []
    for _bh, n_tok, raw_bytes in handle.iter_verified_pages(tok_list):
        row_chunks.append(np.frombuffer(raw_bytes, dtype=np.uint16).reshape(n_tok, layout.row_u16))
    if not row_chunks:
        raise ValueError("RequestTraceHandle contains 0 captured rows")
    return UnpackedPageStoreTrace(forwarded_tokens=tok_list, raw_u16_mat=np.concatenate(row_chunks, axis=0),
                                  raw_layout=layout)


_PACK4_KERN = None


def _pack4_into_cupy(xp, t_i16_2d, dst_u64_2d, col_offset: int) -> None:
    """Single-pass CUDA kernel packing `(N, 4 * n_vw)` `int16` directly into `dst_u64_2d[:, col_offset : col_offset + n_vw]`."""
    global _PACK4_KERN
    if _PACK4_KERN is None:
        _PACK4_KERN = xp.RawKernel(
            r"""
            extern "C" __global__ void fpn_pack4_i15(
                const short* __restrict__ src,
                unsigned long long* __restrict__ dst,
                long long n_quads,
                int dst_cols,
                int col_off,
                int n_vw
            ) {
                long long idx = (long long)blockIdx.x * blockDim.x + threadIdx.x;
                if (idx >= n_quads) return;
                long long row = idx / n_vw;
                long long col = idx % n_vw;
                long long base = idx * 4;
                unsigned long long u0 = (unsigned long long)((int)src[base + 0] + 16384);
                unsigned long long u1 = (unsigned long long)((int)src[base + 1] + 16384);
                unsigned long long u2 = (unsigned long long)((int)src[base + 2] + 16384);
                unsigned long long u3 = (unsigned long long)((int)src[base + 3] + 16384);
                dst[row * dst_cols + col_off + col] = u0 | (u1 << 15) | (u2 << 30) | (u3 << 45);
            }
            """,
            "fpn_pack4_i15",
        )
    t_c = t_i16_2d.contiguous()
    n_rows = int(t_c.shape[0])
    n_vw = int(t_c.shape[1]) // 4
    n_quads = n_rows * n_vw
    if n_quads <= 0:
        return
    src_cp = xp.from_dlpack(t_c)
    blk = 256
    grd = (n_quads + blk - 1) // blk
    _PACK4_KERN((grd,), (blk,), (src_cp, dst_u64_2d, np.int64(n_quads), np.int32(dst_u64_2d.shape[1]), np.int32(col_offset), np.int32(n_vw)))


def _to_rotary_pairs_torch(t, hd: int):
    import torch
    out = torch.empty_like(t)
    half = hd // 2
    out[..., 0::2] = t[..., :half]
    out[..., 1::2] = t[..., half:]
    return out


def _exact_floor_log2_ratio_torch(safe_mx_f64, max_mag: int):
    """Mathematically exact `floor(log2(max_mag / safe_mx))` on GPU via exact IEEE-754 `frexp` + `ldexp`
    (eliminating CUDA `__log2` 1-ULP drift vs CPU glibc `log2` near exact dyadic boundaries!)."""
    import torch
    _, m_exp = torch.frexp(safe_mx_f64)
    k_top = int(math.floor(math.log2(float(max_mag)))) + 1
    e = k_top - m_exp.to(torch.int64)
    e = torch.where(torch.ldexp(safe_mx_f64, e.to(torch.int32)) > float(max_mag), e - 1, e)
    e = torch.where(torch.ldexp(safe_mx_f64, (e + 1).to(torch.int32)) <= float(max_mag), e + 1, e)
    return e


def _quantize_rows_dyadic_torch(
    mat_f32,
    width_pad: int,
    *,
    max_mag: int = FTC.DYN_MAX_QUANT_MAG,
    min_exp: int = -24,
    max_exp: int = 24,
):
    import torch
    N, d_real = int(mat_f32.shape[0]), int(mat_f32.shape[1])
    mf32 = mat_f32.to(torch.float32)
    mx = mf32.abs().amax(dim=1).to(torch.float64) if d_real > 0 else torch.zeros((N,), device=mf32.device, dtype=torch.float64)
    nz = mx > 1e-12
    safe_mx = torch.where(nz, mx, torch.ones_like(mx))
    exp_v = torch.where(
        nz,
        _exact_floor_log2_ratio_torch(safe_mx, max_mag).clamp(min_exp, max_exp),
        torch.full_like(mx, max_exp, dtype=torch.int64),
    )
    nz2 = nz[:, None]
    q = torch.where(nz2, torch.round(torch.ldexp(mf32, exp_v[:, None].to(torch.int32))), torch.zeros_like(mf32))
    min_canon = float((max_mag + 1) // 2)
    if d_real > 0:
        over = q.abs().amax(dim=1) > float(max_mag)
        exp_v = torch.where(over, torch.clamp(exp_v - 1, min=min_exp), exp_v)
        q = torch.where(over[:, None], torch.round(torch.ldexp(mf32, exp_v[:, None].to(torch.int32))), q)
        under = nz & (exp_v < max_exp) & (q.abs().amax(dim=1) < min_canon)
        exp_v = torch.where(under, exp_v + 1, exp_v)
        q = torch.where(under[:, None], torch.round(torch.ldexp(mf32, exp_v[:, None].to(torch.int32))), q)
    clip_lim = float(max_mag)
    q_i16 = q.clamp(-clip_lim, clip_lim).to(torch.int16)
    if width_pad == d_real:
        return q_i16, exp_v
    out = torch.zeros((N, width_pad), device=mat_f32.device, dtype=torch.int16)
    out[:, :d_real] = q_i16
    return out, exp_v


_ZERO_SUBTREE_GPU_CACHE: dict[int, list] = {}


def _get_zero_subtree_hashes_gpu(B, xp, max_depth: int) -> list:
    from ..backend import field_gpu as FG, poseidon2 as PS
    from ..circuit import poseidon2_merkle as P2M

    cached = _ZERO_SUBTREE_GPU_CACHE.get(max_depth)
    if cached is not None:
        return cached
    cst = B._p2_cst(PS._RC_FLAT, PS._DIAG)
    z_list = [xp.zeros((1, 4), dtype=xp.uint64)]
    pair_d = xp.empty((2, 4), dtype=xp.uint64)
    for _ in range(max_depth):
        pair_d[0] = z_list[-1][0]
        pair_d[1] = z_list[-1][0]
        nxt_d = xp.empty((1, 4), dtype=xp.uint64)
        FG._k_p2_merkle((1,), (1,), (pair_d, np.int64(1), np.uint64(P2M.TAG_NODE), cst, nxt_d))
        z_list.append(nxt_d)
    _ZERO_SUBTREE_GPU_CACHE[max_depth] = z_list
    return z_list


def _batched_sparse_6region_roots_gpu(
    B,
    xp,
    tree_depth: int,
    st_slices: list,
    am_slices: list,
    kv_slices: list,
    kr_slices: list,
    ql_slices: list,
    gn_slices: list,
) -> list[tuple[int, int, int, int]]:
    """Compute exact depth-`tree_depth` 4-quadrant Merkle roots across `M` requests 100% on GPU
    in batched sparse passes with ONE final `.get()` sync (100% bit-identical to dense `2^D` tree!)."""
    from ..backend import field_gpu as FG, poseidon2 as PS
    from ..circuit import poseidon2_merkle as P2M

    M = len(st_slices)
    z_hashes_d = _get_zero_subtree_hashes_gpu(B, xp, tree_depth)
    cst = B._p2_cst(PS._RC_FLAT, PS._DIAG)
    q_depth = tree_depth - 2
    hq_depth = tree_depth - 3
    inter_d = xp.empty((2 * M, 4), dtype=xp.uint64)

    def _compress_gpu(left_d, right_d):
        inter_d[0::2] = left_d
        inter_d[1::2] = right_d
        out_d = xp.empty((M, 4), dtype=xp.uint64)
        FG._k_p2_merkle(((M + 127) // 128,), (128,), (inter_d, np.int64(M), np.uint64(P2M.TAG_NODE), cst, out_d))
        return out_d

    def _region_roots_gpu(slices: list, reg_depth: int):
        max_act = max((int(s.shape[0]) for s in slices), default=0)
        if max_act == 0:
            return xp.broadcast_to(z_hashes_d[reg_depth], (M, 4)).copy()
        sub_d = 0 if max_act <= 1 else (max_act - 1).bit_length()
        n_pad = 1 << sub_d
        cur_d = xp.zeros((M * n_pad, 4), dtype=xp.uint64)
        for m_i, sl in enumerate(slices):
            n_m = int(sl.shape[0])
            if n_m > 0:
                cur_d[m_i * n_pad:m_i * n_pad + n_m] = sl
        for _ in range(sub_d):
            n_par = int(cur_d.shape[0]) // 2
            nxt_d = xp.empty((n_par, 4), dtype=xp.uint64)
            FG._k_p2_merkle(
                ((n_par + 127) // 128,), (128,),
                (cur_d, np.int64(n_par), np.uint64(P2M.TAG_NODE), cst, nxt_d),
            )
            cur_d = nxt_d
        for lvl in range(sub_d, reg_depth):
            cur_d = _compress_gpu(cur_d, z_hashes_d[lvl])
        return cur_d

    r_st = _region_roots_gpu(st_slices, q_depth)
    r_am = _region_roots_gpu(am_slices, q_depth)
    r_kv = _region_roots_gpu(kv_slices, hq_depth)
    r_kr = _region_roots_gpu(kr_slices, hq_depth)
    r_ql = _region_roots_gpu(ql_slices, hq_depth)
    r_gn = _region_roots_gpu(gn_slices, hq_depth)

    q2 = _compress_gpu(r_kv, r_kr)
    q3 = _compress_gpu(r_ql, r_gn)
    top_l = _compress_gpu(r_st, r_am)
    top_r = _compress_gpu(q2, q3)
    roots_m4 = _compress_gpu(top_l, top_r).get()
    return [(int(roots_m4[m_i, 0]), int(roots_m4[m_i, 1]), int(roots_m4[m_i, 2]), int(roots_m4[m_i, 3])) for m_i in range(M)]


# =====================================================================================================================
# The ONE PageStore -> unified trace entry point
# =====================================================================================================================
def build_unified_trace_from_pagestore(
    raw_u16_mat: np.ndarray,
    layout,
    env: FTC.FullInferenceEnvelope,
    mc: FMC.MoEModelCommitment,
    weights,
    *,
    n_prompt: int,
    gen_tokens: Sequence[int],
    salt_seed: bytes | None = None,
    root_only: bool = False,
    B=None,
):
    """Captured `PageStore` rows -> `(trace_root_fp4, salt_seed)` (`root_only`) or the full unified
    `FullTraceCommitment`; both paths quantize + hash the SAME leaves (`unified_trace.build_unified_trace`)."""
    from . import unified_trace as UT
    rec = UT.record_from_pagestore_rows(raw_u16_mat, layout, mc, n_prompt=n_prompt, gen_tokens=gen_tokens,
                                        device=getattr(weights, "device", None))
    return UT.build_unified_trace(env, mc, rec, weights, salt_seed=salt_seed, root_only=root_only, B=B)


def check_trace_region_capacities(env: FTC.FullInferenceEnvelope, mc: FMC.MoEModelCommitment, n_exec: int,
                                  n_gen_slots: int) -> None:
    """Enforce the exact 4-quadrant leaf bounds of the unified trace BEFORE serving / allocating anything."""
    from .unified_trace import N_SLOTS
    g = mc.geom
    if n_exec < 1 or n_exec > env.t_pad:
        raise ValueError(f"n_exec={n_exec} outside [1, t_pad={env.t_pad}]")
    quarter = 1 << (env.trace_tree_depth - 2)
    half_q = quarter // 2
    n_st = n_exec * (g.n_layers + 1)
    n_am = n_exec * g.n_layers * N_SLOTS * env.menv.s_k_max
    n_kv = env.n_kv_pages_max * g.n_layers * g.n_kv_heads
    n_kr = n_exec * g.n_layers * g.n_kv_heads
    n_ql = n_exec * g.n_layers * g.n_q_heads
    if n_st > quarter or n_am > quarter or n_kv > half_q or n_kr > half_q or n_ql > half_q or n_gen_slots > half_q:
        raise ValueError(
            f"trace_tree_depth={env.trace_tree_depth} (quarter={quarter}, half_q={half_q}) insufficient for "
            f"(n_st={n_st}, n_am={n_am}, n_kv={n_kv}, n_kr={n_kr}, n_ql={n_ql}, n_gen_slots={n_gen_slots})"
        )


U16_BLOB_MAGIC = b"FPN3U16\x00"


def write_atomic_u16(dst_path: Path, mat_u16: np.ndarray, *, fsync_file: bool = False) -> None:
    """Persist `(rows, cols)` `uint16` capture slice atomically with `0600` permissions."""
    arr = np.ascontiguousarray(mat_u16, dtype="<u2")
    if arr.ndim != 2:
        raise ValueError(f"write_atomic_u16 expects 2D uint16 array, got {arr.shape}")
    tmp = dst_path.parent / f".{dst_path.name}.tmp"
    fd = os.open(str(tmp), os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
    try:
        os.fchmod(fd, 0o600)
        os.write(fd, struct.pack("<8sII", U16_BLOB_MAGIC, int(arr.shape[0]), int(arr.shape[1])))
        mv = memoryview(arr).cast("B")
        off = 0
        tot = len(mv)
        while off < tot:
            off += os.write(fd, mv[off:])
        if fsync_file:
            os.fsync(fd)
    finally:
        os.close(fd)
    os.replace(tmp, dst_path)


def validate_atomic_u16_header(src_path: Path) -> bool:
    """Return True iff `src_path` exists and has a complete, non-truncated `FPN3U16` payload.
    Only `FileNotFoundError` returns `False`; unexpected I/O errors (`OSError`, e.g. `PermissionError`,
    `IsADirectoryError`, `EIO`, `EMFILE`) propagate via single-fd `open + fstat` so callers never
    confuse a filesystem error with an absent capture."""
    try:
        with open(src_path, "rb") as f:
            st_size = os.fstat(f.fileno()).st_size
            if st_size < 16:
                return False
            hdr = f.read(16)
        if len(hdr) != 16:
            return False
        magic, rows, cols = struct.unpack("<8sII", hdr)
        return magic == U16_BLOB_MAGIC and st_size == 16 + 2 * int(rows) * int(cols)
    except FileNotFoundError:
        return False


def read_atomic_u16(src_path: Path) -> np.ndarray:
    """Load and validate a persisted `(rows, cols)` `uint16` capture slice."""
    with open(src_path, "rb") as f:
        raw = f.read()
    if len(raw) < 16:
        raise ValueError("truncated u16 capture header")
    magic, rows, cols = struct.unpack("<8sII", raw[:16])
    if magic != U16_BLOB_MAGIC or len(raw) != 16 + 2 * int(rows) * int(cols):
        raise ValueError("corrupted or truncated u16 capture payload")
    return np.frombuffer(raw, dtype="<u2", offset=16).reshape(int(rows), int(cols)).astype(np.uint16, copy=True)


def batch_unified_trace_roots(
    items: Sequence[tuple[object, Sequence[int], int, Sequence[int], bytes | None]],
    layout,
    env: FTC.FullInferenceEnvelope,
    mc: FMC.MoEModelCommitment,
    weights,
    *,
    B,
    return_raw_u16: bool | Sequence[int] = True,
    write_u16_paths: Sequence[Path | None] | None = None,
) -> list[tuple[tuple[int, int, int, int], bytes, np.ndarray | None]]:
    """Online `C_pre` roots of `M` settled requests in ONE batched pass: `(handle, forwarded_tokens, n_prompt, gen_tokens, salt_seed)` ->
    `[(trace_root_fp4, salt_seed, raw_u16 | None)]`; optionally persists each chain-verified `u16` slice atomically
    for the challenge / prover daemon (which rebuilds the bit-identical full trace from it)."""
    import concurrent.futures
    import torch
    from . import unified_trace as UT
    M = len(items)
    if M == 0:
        return []
    n_ex = [int(np_m) + max(0, len(gt_m) - 1) for (_h, _f, np_m, gt_m, _s) in items]
    offs = np.concatenate([[0], np.cumsum(n_ex)]).astype(np.int64)
    on_cuda = torch.cuda.is_available() and str(getattr(weights, "device", "cpu")).startswith("cuda")
    if on_cuda:
        pin_t = _get_batch_pinned_u16(int(offs[-1]), layout.row_u16)
        pin = pin_t.numpy()
    else:
        pin = np.zeros((int(offs[-1]), layout.row_u16), dtype=np.uint16)

    def _stage(m: int) -> None:
        """Verify request m's 16-token BLAKE2b page chain and copy its rows into the shared (pinned) batch buffer."""
        h_m, fwd_m = items[m][0], items[m][1]
        o, end = int(offs[m]), int(offs[m + 1])
        for _bh, n_tok, raw_bytes in h_m.iter_verified_page_views([int(t) for t in fwd_m]):
            take = min(n_tok, end - o)
            if take > 0:                       # rows beyond n_exec are still chain-verified, never copied
                pin[o:o + take] = np.frombuffer(raw_bytes, dtype=np.uint16).reshape(n_tok, layout.row_u16)[:take]
                o += take
        if o != end:
            raise ValueError("pagestore_token_count_insufficient")

    with concurrent.futures.ThreadPoolExecutor(max_workers=min(8, M)) as pool:
        list(pool.map(_stage, range(M)))
    raws = [pin[offs[m]:offs[m + 1]] for m in range(M)]
    for m in range(M):
        if write_u16_paths is not None and write_u16_paths[m] is not None:
            write_atomic_u16(write_u16_paths[m], raws[m])

    def _build():
        dev_all = (torch.from_numpy(pin[:int(offs[-1])].view(np.int16)).to(weights.device, non_blocking=True)
                   if on_cuda else None)
        recs = [UT.record_from_pagestore_rows(raws[m], layout, mc, n_prompt=int(items[m][2]), gen_tokens=items[m][3],
                                              raw_dev=None if dev_all is None else dev_all[offs[m]:offs[m + 1]])
                for m in range(M)]
        return UT.build_unified_traces(env, mc, recs, weights, salt_seeds=[it[4] for it in items], root_only=True, B=B)

    if on_cuda:
        # The commit thread runs NEXT TO the serving engine: launch every torch AND cupy kernel of the pass on ONE
        # dedicated non-default stream (cupy wraps the torch stream, so cross-library producer/consumer order is the
        # stream order), never on the legacy default stream that implicitly serialises against the engine's streams.
        import cupy as cp
        st = _commit_stream(weights.device)
        with torch.cuda.stream(st), cp.cuda.ExternalStream(st.cuda_stream, st.device.index):
            res = _build()
        st.synchronize()           # the pinned batch buffer may be reused by the next pass only after its H2D landed
    else:
        res = _build()
    keep = (set(range(len(raws))) if return_raw_u16 is True else set() if not return_raw_u16
            else {int(i) for i in return_raw_u16})     # copy only the requested slices out of the shared pinned buffer
    return [(r, s_, (np.array(raw, copy=True) if m in keep else None)) for m, ((r, s_), raw) in enumerate(zip(res, raws))]
