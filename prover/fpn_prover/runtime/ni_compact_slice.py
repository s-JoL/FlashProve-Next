# SPDX-License-Identifier: Apache-2.0
"""One-shot non-interactive (`NI`, `challenge_mode = 0`) compact witness slicing with 0 s activation release (`C4`).

In `NI` mode the spot-check seed is fixed by the pre-commitment alone,

    spot_seed = BLAKE2b-256(C_pre, person = "FPN3-SPOT-v1")          (`challenge_mode = 0`, empty `c_ext`)

(`FullInferenceStatement.spot_seed_bytes`; `challenge_mode = 1` appends the client's 32-byte `c_ext`). The
`challenge_mode` byte is part of `pre_commit_core`, so an `NI` `C_pre` can never be replayed as an `ExtSeed`
`C_pre` (or vice versa). Because the seed is known the moment the trace is committed, the server can open
ONLY the drawn leaves right away:

  1. `extract_ni_compact_job_and_release` turns the generation's statement into `stmt_ni`
     (`challenge_mode = 0`, `c_ext = b""`), builds (or receives) the full `FullTraceCommitment`, and extracts
     the compact `FullInferenceWitness` (the `m_emb` / `m_attn` / `m_mlp` / `m_gen` opened leaves + Merkle
     siblings, DFA openings; MB-scale instead of the `300-560 MB` raw `u16` activation matrix);
  2. it enqueues `{"stmt": stmt_ni, "wit": wit}` on the `Spool` and, in a `finally`, immediately closes
     the `PageStore` request handle and trims its now-unpinned pages (0 B awaiting-challenge `.u16` spill,
     0 B unchallenged RAM pool);
  3. the HTTP / SSE response carries an `fpn_receipt` with `challenge_mode = 0`; the client only polls
     `GET /v1/proofs/{proof_id}` (no `/challenge` round trip). `challenge_mode = 1` (`fpn.mode = "post_commit"`)
     keeps the existing two-phase flow unchanged.

Server / daemon integration is two call sites (`resolve_challenge_mode` + `extract_ni_compact_job_and_release`
in the completion handler, `job_witness_or_none` in `prover_daemon.py` before witness re-extraction).
"""

from __future__ import annotations

import dataclasses
import hashlib
import pickle
import time
from collections.abc import Callable
from dataclasses import dataclass

from . import full_trace_commit as FTC
from . import full_witness as FW

NI_MODE = 0
POST_COMMIT_MODE = 1
MODE_BY_NAME = {"ni": NI_MODE, "post_commit": POST_COMMIT_MODE, "ext_seed": POST_COMMIT_MODE}
DEFAULT_MAX_JOB_BYTES = 3 << 20
NI_JOB_VERSION = 4

# ---------------------------------------------------------------------------------------------- compact encoding
# Every opening the witness takes from the STATIC model commitment (weight tiles, norm / rope / embedding /
# lm_head leaves with their Merkle paths) is re-opened by the daemon from its own copy of the same commitment, so the
# queued job carries only a reference.  Trace-derived openings (activation states, KV pages, LSE, a_mlp ...) stay
# verbatim; small-valued int64 arrays are stored in the narrowest exact integer dtype and the payload is
# zlib-compressed.  Decoding is exact (`expand_witness(compact_witness(w), mc) == w`; checked in tests).
_MODEL_FIELDS = {
    "emb_row_open": "embed_row", "gen_lm_open": "lm_row",
    "attn_norm_open": "norm", "mlp_norm_open": "norm", "gen_fnorm_open": "norm",
    "attn_rope_q_open": "rope", "attn_rope_p_open": "rope",
    "attn_wq_open": "tile", "attn_wk_open": "tile", "attn_wv_open": "tile", "attn_wo_open": "tile",
    "mlp_wgate_open": "tile", "mlp_wup_open": "tile", "mlp_wdown_open": "tile",
}


def _ref(kind: str, d: dict, geom):
    if kind in ("embed_row", "lm_row"):
        return ("@m", kind, int(d["tok_id"]), int(d["leaf_idx"]))
    if kind == "norm":
        return ("@m", kind, int(d["leaf_idx"]) - int(geom.norm_base), int(d["leaf_idx"]))
    if kind == "rope":
        return ("@m", kind, int(d["pos"]), int(d["leaf_idx"]))
    return ("@m", "tile", int(d["leaf_idx"]), int(d["leaf_idx"]))


def _open_ref(r, mc):
    _tag, kind, arg, leaf = r
    d = {"embed_row": mc.open_embed_row, "lm_row": mc.open_lm_row, "norm": mc.open_norm, "rope": mc.open_rope,
         "tile": mc.open_proj_tile}[kind](arg)
    if int(d["leaf_idx"]) != leaf:
        raise ValueError(f"NI job model reference {kind}:{arg} re-opened leaf {d['leaf_idx']} != {leaf}")
    return d


def _narrow(x):
    import numpy as np
    if isinstance(x, np.ndarray):
        if x.dtype == np.int64 and x.size:
            lo, hi = int(x.min()), int(x.max())
            for dt in (np.int8, np.int16, np.int32):
                if np.iinfo(dt).min <= lo and hi <= np.iinfo(dt).max:
                    return ("@n", x.astype(dt))
        return x
    if isinstance(x, dict):
        return {k: _narrow(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_narrow(v) for v in x]
    return x


def _widen(x):
    import numpy as np
    if isinstance(x, tuple) and len(x) == 2 and x[0] == "@n":
        return x[1].astype(np.int64)
    if isinstance(x, dict):
        return {k: _widen(v) for k, v in x.items()}
    if isinstance(x, list):
        return [_widen(v) for v in x]
    return x


def _map_model(x, kind, fn):
    if isinstance(x, list):
        return [_map_model(v, kind, fn) for v in x]
    return fn(kind, x)


def compact_witness(wit: FW.FullInferenceWitness) -> bytes:
    """zlib-compressed pickle of the witness with static-model openings replaced by references.  The unified
    sublayers' `wit.unified = {mc, trace}` must already be FROZEN (`full_witness.freeze_unified_witness`: replay logs
    of exactly the openings the circuit reads), never the multi-GiB live commitment / trace."""
    import zlib
    uni = getattr(wit, "unified", None)
    if uni is not None and not all(isinstance(uni.get(k), FW._RepObj) for k in ("mc", "trace")):
        raise ValueError("compact NI jobs need a frozen unified witness (full_witness.freeze_unified_witness)")
    out = {}
    for f in dataclasses.fields(wit):
        v = getattr(wit, f.name)
        kind = _MODEL_FIELDS.get(f.name)
        out[f.name] = _map_model(v, kind, lambda k, d: _ref(k, d, wit.geom)) if kind else _narrow(v)
    return zlib.compress(pickle.dumps(out, protocol=pickle.HIGHEST_PROTOCOL), 1)


def expand_witness(blob: bytes, model_com) -> FW.FullInferenceWitness:
    import zlib
    data = pickle.loads(zlib.decompress(blob))
    kw = {}
    for name, v in data.items():
        kw[name] = _map_model(v, None, lambda _k, r: _open_ref(r, model_com)) if name in _MODEL_FIELDS else _widen(v)
    return FW.FullInferenceWitness(**kw)


def resolve_challenge_mode(fpn_opts: dict | None, default: str = "post_commit") -> int:
    """Map the request's `fpn.mode` (or the server's `--default-challenge-mode`) to `challenge_mode`."""
    mode = (fpn_opts or {}).get("mode", default)
    if isinstance(mode, int) and mode in (NI_MODE, POST_COMMIT_MODE):
        return mode
    try:
        return MODE_BY_NAME[str(mode).strip().lower()]
    except KeyError as exc:
        raise ValueError(f"unknown fpn.mode {mode!r} (expected 'ni' or 'post_commit')") from exc


def to_ni_statement(stmt: FTC.FullInferenceStatement) -> FTC.FullInferenceStatement:
    """Return the `challenge_mode = 0` twin of a statement (empty `c_ext`; `C_pre` binds the mode byte)."""
    return dataclasses.replace(
        stmt, challenge_mode=NI_MODE, c_ext=b"", nonce_s=FTC.derive_ni_nonce_s(stmt),
    )


def ni_spot_seed(stmt_ni: FTC.FullInferenceStatement) -> bytes:
    """Independent restatement of the `NI` seed derivation: `BLAKE2b(C_pre)` with the `FPN3-SPOT-v1` person."""
    if stmt_ni.challenge_mode != NI_MODE or len(stmt_ni.c_ext) != 0:
        raise ValueError("ni_spot_seed requires challenge_mode = 0 with an empty c_ext")
    return hashlib.blake2b(stmt_ni.c_pre(), digest_size=32, person=b"FPN3-SPOT-v1\x00\x00\x00\x00").digest()


def build_ni_receipt(proof_id: str, stmt_ni: FTC.FullInferenceStatement) -> dict:
    """Inline `fpn_receipt` for `NI` (`<= 1 KiB`): the client polls `GET /v1/proofs/{proof_id}` directly."""
    from . import state_seal as SS
    ni_spot_seed(stmt_ni)
    rec = SS.build_online_receipt(proof_id=proof_id, stmt=stmt_ni)
    rec["challenge_mode"] = NI_MODE
    rec["proof_url"] = f"/v1/proofs/{proof_id}"
    return rec


@dataclass
class NiCompactJob:
    proof_id: str
    stmt: FTC.FullInferenceStatement
    wit: FW.FullInferenceWitness
    receipt: dict
    job_bytes: int                   # serialized Spool job size (the only per-request state that survives)
    extract_s: float                 # witness extraction wall time
    released_at: float               # `time.monotonic()` when the PageStore handle was closed
    pages_trimmed: int


def _release_pagestore(store, runner_rid: str | None, trim: bool) -> int:
    if store is None or not runner_rid:
        return 0
    h = store.handle(runner_rid)
    if h is None:
        return 0
    tips = (getattr(h, "_tip", None), getattr(h, "_tail_hash", None))
    store.close_request(runner_rid)
    if trim and tips and hasattr(store, "trim_chain"):
        return int(store.trim_chain(*tips))
    return 0


def extract_ni_compact_job_and_release(
    *,
    proof_id: str,
    env: FTC.FullInferenceEnvelope,
    stmt: FTC.FullInferenceStatement,
    model_com,
    trace_com: FTC.FullTraceCommitment | Callable[[], FTC.FullTraceCommitment],
    cot_tokens: list[int],
    dfa_tree=None,
    hist_tokens: list[int] | None = None,
    stop_tokens: list[int] | None = None,
    prev_st_words=None,
    next_st_words=None,
    vis_dfa_states: list[int] | None = None,
    dfa_next_q=None,
    dfa_accept_after=None,
    store=None,
    runner_rid: str | None = None,
    spool=None,
    trim_pages: bool = True,
    max_job_bytes: int = DEFAULT_MAX_JOB_BYTES,
    B=None,
) -> NiCompactJob:
    """Extract the compact `NI` witness job, enqueue it, and release the request's `PageStore` pages at once.

    `trace_com` is either the full (non-root-only) `FullTraceCommitment` or a zero-argument builder (e.g.
    `PSB.build_unified_trace_from_pagestore(..., root_only=False)` over the still-open handle). The
    handle is closed in a `finally` block, so raw activations are released even if extraction fails."""
    try:
        stmt_ni = stmt if stmt.challenge_mode == NI_MODE else to_ni_statement(stmt)
        ni_spot_seed(stmt_ni)
        t0 = time.perf_counter()
        tc = trace_com() if callable(trace_com) else trace_com
        if tuple(tc.trace_root) != tuple(stmt_ni.trace_root):
            raise ValueError("FullTraceCommitment root does not match the statement trace_root")
        wit = FW.extract_welded_witness(
            env, stmt_ni, model_com, tc, dfa_tree,
            cot_tokens=list(cot_tokens), hist_tokens=hist_tokens, stop_tokens=stop_tokens,
            prev_st_words=prev_st_words, next_st_words=next_st_words, vis_dfa_states=vis_dfa_states,
            dfa_next_q=dfa_next_q, dfa_accept_after=dfa_accept_after, B=B,
        )
        # compact job: replace the multi-GiB unified commitment / trace by the exact openings the circuit reads
        wit = FW.freeze_unified_witness(env, stmt_ni, wit)
        del tc
        extract_s = time.perf_counter() - t0
    finally:
        trimmed = _release_pagestore(store, runner_rid, trim_pages)
        released_at = time.monotonic()
    job = {
        "v": NI_JOB_VERSION,
        "mode": "ni",
        "proof_id": proof_id,
        "env": env,
        "stmt": stmt_ni,
        "wit_compact": compact_witness(wit),
        "created": time.time(),
    }
    blob = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)
    if len(blob) > max_job_bytes:
        raise ValueError(f"NI compact job {len(blob)} B exceeds the {max_job_bytes} B ceiling")
    if spool is not None:
        spool.submit(proof_id, job)
    return NiCompactJob(
        proof_id=proof_id, stmt=stmt_ni, wit=wit, receipt=build_ni_receipt(proof_id, stmt_ni),
        job_bytes=len(blob), extract_s=extract_s, released_at=released_at, pages_trimmed=trimmed,
    )


def job_witness_or_none(job: dict, model_com=None) -> FW.FullInferenceWitness | None:
    """Daemon hook: a pre-extracted `NI` witness (skip trace reconstruction) or None for `post_commit` jobs.
    Compact jobs re-open their static-model leaves from `model_com` (the daemon's copy of the commitment)."""
    wit = job.get("wit")
    blob = job.get("wit_compact")
    if wit is None and blob is None:
        return None
    stmt = job["stmt"]
    if job.get("mode") != "ni" or stmt.challenge_mode != NI_MODE or len(stmt.c_ext) != 0:
        raise ValueError("compact witness jobs must be challenge_mode = 0 NI jobs")
    ni_spot_seed(stmt)
    if wit is None:
        if model_com is None:
            raise ValueError("compact NI job needs the model commitment to re-open static leaves")
        wit = expand_witness(blob, model_com)
    return wit
