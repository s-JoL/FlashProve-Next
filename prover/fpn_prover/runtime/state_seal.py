# SPDX-License-Identifier: Apache-2.0
"""Multi-Turn Constant-Length AEAD State Sealing & `<1 KiB` Online Commitment Receipt (`v3.0`).

Implements:
  1. Strict constant-length (`STATE_BLOB_FIXED_BYTES = 8,192 B <= 16 KiB`, zero length transitions
     across all legal token counts in the envelope!) 256-bit AEAD (`BLAKE2b-256` CTR + Encrypt-then-MAC
     with constant-time `hmac.compare_digest`) sealing `(turn, history_tokens, prev_st_words)`
     cryptographically bound via AAD to `(model_id || St_new)`;
  2. Compact `<= 1 KiB` online response commitment receipt (`build_online_receipt`) returned in Phase 1
     BEFORE the client reveals its unpredictable 256-bit audit challenge `c_ext`.
"""
from __future__ import annotations

import hashlib
import hmac
import json
import os
import struct

import numpy as np

from . import full_trace_commit as FTC

STATE_BLOB_FIXED_BYTES = 8192    # Strictly constant <= 16 KiB across the entire public envelope (0 length transitions!)
STATE_MAGIC = b"FPN3ST03"
AEAD_OVERHEAD = 48               # 16B nonce + 32B MAC tag


def _blake2b_keystream(enc_key: bytes, nonce16: bytes, length: int) -> bytes:
    out = bytearray()
    ctr = 0
    while len(out) < length:
        blk = hashlib.blake2b(
            nonce16 + struct.pack("<Q", ctr),
            key=enc_key,
            digest_size=64,
            person=b"fpn3-aead-stream",
        ).digest()
        out.extend(blk)
        ctr += 1
    return bytes(out[:length])


def _aead_encrypt_stdlib(key32: bytes, nonce16: bytes, plaintext: bytes, aad: bytes) -> bytes:
    enc_k = hashlib.blake2b(b"enc", key=key32, digest_size=32, person=b"fpn3-kdf").digest()
    mac_k = hashlib.blake2b(b"mac", key=key32, digest_size=32, person=b"fpn3-kdf").digest()
    ks = _blake2b_keystream(enc_k, nonce16, len(plaintext))
    ct = bytes(a ^ b for a, b in zip(plaintext, ks))
    mac_in = struct.pack("<QQ", len(aad), len(ct)) + aad + nonce16 + ct
    tag = hashlib.blake2b(mac_in, key=mac_k, digest_size=32, person=b"fpn3-aead-tag").digest()
    return nonce16 + ct + tag


def _aead_decrypt_stdlib(key32: bytes, blob: bytes, aad: bytes) -> bytes:
    if len(blob) != STATE_BLOB_FIXED_BYTES:
        raise ValueError(f"invalid state_blob length {len(blob)} != {STATE_BLOB_FIXED_BYTES}")
    nonce16 = blob[:16]
    ct = blob[16:-32]
    tag = blob[-32:]
    enc_k = hashlib.blake2b(b"enc", key=key32, digest_size=32, person=b"fpn3-kdf").digest()
    mac_k = hashlib.blake2b(b"mac", key=key32, digest_size=32, person=b"fpn3-kdf").digest()
    mac_in = struct.pack("<QQ", len(aad), len(ct)) + aad + nonce16 + ct
    exp_tag = hashlib.blake2b(mac_in, key=mac_k, digest_size=32, person=b"fpn3-aead-tag").digest()
    if not hmac.compare_digest(tag, exp_tag):
        raise ValueError("AEAD authentication failed on state_blob")
    ks = _blake2b_keystream(enc_k, nonce16, len(ct))
    return bytes(a ^ b for a, b in zip(ct, ks))


def seal_multiturn_state(
    wrap_key_32: bytes,
    *,
    model_id_bytes: bytes,
    st_new_bytes: bytes,
    turn: int,
    history_tokens: list[int],
    st_anchor_words: np.ndarray | None = None,
    pub_tok_used: int = 0,
    fixed_bytes: int = STATE_BLOB_FIXED_BYTES,
) -> bytes:
    """Encrypt `(turn, history_tokens, st_anchor_words, pub_tok_used)` into a strictly constant-size `fixed_bytes` blob."""
    if len(wrap_key_32) != 32:
        raise ValueError("wrap_key_32 must be 32 bytes")
    if len(model_id_bytes) != 32 or len(st_new_bytes) != 32:
        raise ValueError("model_id_bytes and st_new_bytes must be 32 bytes")
    if fixed_bytes != STATE_BLOB_FIXED_BYTES:
        raise ValueError(f"fixed_bytes must equal STATE_BLOB_FIXED_BYTES={STATE_BLOB_FIXED_BYTES}")

    tok_bytes = struct.pack(f"<{len(history_tokens)}I", *[int(t) for t in history_tokens]) if history_tokens else b""
    w_arr = np.zeros((0,), dtype="<u8") if st_anchor_words is None else np.asarray(st_anchor_words, dtype="<u8").ravel()
    w_bytes = w_arr.tobytes()
    hdr = STATE_MAGIC + struct.pack("<IIII", int(turn), len(history_tokens), len(w_arr), int(pub_tok_used))
    raw = hdr + tok_bytes + w_bytes
    pt_cap = fixed_bytes - AEAD_OVERHEAD
    if len(raw) > pt_cap:
        raise ValueError(f"multi-turn state payload {len(raw)} B exceeds envelope capacity {pt_cap} B")
    padded = raw + b"\x00" * (pt_cap - len(raw))

    aad = model_id_bytes + st_new_bytes
    blob = _aead_encrypt_stdlib(wrap_key_32, os.urandom(16), padded, aad)
    if len(blob) != STATE_BLOB_FIXED_BYTES:
        raise RuntimeError("sealed state_blob size invariant violated")
    return blob


def unseal_multiturn_state(
    wrap_key_32: bytes,
    blob: bytes,
    *,
    expected_model_id_bytes: bytes,
    expected_st_prev_bytes: bytes,
    return_pub_tok_used: bool = False,
):
    """Verify & decrypt `state_blob` -> `(turn, history_tokens, st_anchor_words_u64_1d[, pub_tok_used])`."""
    aad = expected_model_id_bytes + expected_st_prev_bytes
    pt = _aead_decrypt_stdlib(wrap_key_32, blob, aad)
    if len(pt) < 24 or pt[:8] != STATE_MAGIC:
        raise ValueError("corrupted state_blob header")
    turn, n_tok, n_words, pub_tok_used = struct.unpack("<IIII", pt[8:24])
    tok_end = 24 + 4 * n_tok
    w_end = tok_end + 8 * n_words
    if w_end > len(pt):
        raise ValueError("corrupted state_blob payload bounds")
    toks = [int(x) for x in struct.unpack(f"<{n_tok}I", pt[24:tok_end])] if n_tok > 0 else []
    words = np.frombuffer(pt[tok_end:w_end], dtype="<u8").astype(np.uint64).copy() if n_words > 0 else np.zeros((0,), dtype=np.uint64)
    if return_pub_tok_used:
        return int(turn), toks, words, int(pub_tok_used)
    return int(turn), toks, words


def build_online_receipt(
    *,
    proof_id: str,
    stmt: FTC.FullInferenceStatement,
) -> dict:
    """Build the compact `<= 1 KiB` Phase-1 online commitment receipt returned BEFORE client `c_ext` challenge.
    Notice: ZERO `eos_id`, ZERO `n_reason` / CoT token count, ZERO architecture fields!"""
    rec = {
        "v": 3,
        "proof_id": proof_id,
        "model_id": FTC.FullInferenceStatement._root_bytes(stmt.model_id).hex(),
        "trace_root": FTC.FullInferenceStatement._root_bytes(stmt.trace_root).hex(),
        "dfa_root": FTC.FullInferenceStatement._root_bytes(stmt.dfa_root).hex(),
        "c_pre": stmt.c_pre().hex(),
        "st_prev": stmt.st_prev.hex(),
        "st_new": stmt.st_new.hex(),
        "nonce_s": stmt.nonce_s.hex(),
        "finish_reason": int(stmt.finish_reason),
        "dfa_active": int(stmt.dfa_active),
    }
    raw_len = len(json.dumps(rec, separators=(",", ":")).encode("utf-8"))
    if raw_len > 1024:
        raise AssertionError(f"Online receipt {raw_len} B exceeds 1 KiB ceiling!")
    return rec
