# SPDX-License-Identifier: Apache-2.0
"""Zero-Duplication Salted 4-Quadrant `FullTraceCommitment` & Stratified Welded Witness Extractor.

Pairs with `full_model_commit.MoEModelCommitment` (the ONE unified model commitment) to commit 100% of a Transformer request's
execution trajectory (`prompt + hidden CoT + visible reply`) into ONE salted Poseidon2 Merkle
root (`trace_root`), supporting:
  - Quadrant `(0, 0)` (`DOM_TR_STATE = 10`): `(h_in[t, l], h_mid[t, l], o_attn[t, l])` for every
    executed position `t in [0, n_exec)` and `l in [0, L]` (`l = L` stores terminal `h_L[t]`);
  - Quadrant `(0, 1)` (`DOM_TR_MLP = 11`): SwiGLU intermediate `a_mlp[t, l, c]` across ALL
    `c in [0, s_k_down)` `K`-chunks (`0` truncation even at `d_ff = 9,728` on `Qwen3-4B`!);
  - Quadrant `(1, 0)` (`DOM_TR_KV = 12`): 16-token paged causal `(K_post, V)` leaves across ALL
    `n_kv_pages_max` context pages, layers, and KV heads;
  - Quadrant `(1, 1)` (`DOM_TR_LSE_GEN = 13`):
      * `[0 .. n_exec * L)`: native FlashAttention `softmax_lse_q8[t, l, 0..n_q_heads-1]`;
      * `[quarter // 2 .. quarter // 2 + n_gen)`: emitted token generation records `(g, gen_step, gen_tok, logit_q8)`.

Stratified sampling (`spot_seed = BLAKE2b(C_pre || c_ext)`):
  - Separates **Prefill Pool (`t in [0, n_prompt)`)** and **Decode Pool (`t in [decode_start, n_exec)`)**
    across `sp_emb`, `sp_attn_sub`, and `sp_mlp_sub` so long prompts NEVER dilute decode cheat detection!
  - Zero `eos_id` or architecture fields in `FullInferenceStatement` (`pub.bin` leaks 0 model-family bits!).
"""
from __future__ import annotations

import hashlib
import math
import secrets
import struct
from dataclasses import dataclass, field

import numpy as np

from ..backend import poseidon2 as PS
from ..backend import relation2 as R2
from ..backend.field import P
from ..circuit import poseidon2_merkle as P2M
from . import full_model_commit as FMC

DOM_TR_STATE = 10
DOM_TR_MLP = 11
DOM_TR_KV = 12
DOM_TR_LSE = 13
DOM_TR_GEN = 14
DOM_STATE_ANCHOR = 15
DOM_TR_KRAW = 16
DOM_SALT_PRF = 99

# Spot-check draw domains (strictly separated per pool!)
DRAW_DOM_EMB = 21
DRAW_DOM_ATTN = 22
DRAW_DOM_MLP = 23
DRAW_DOM_GEN = 24

KV_PAGE_TOKS = 16
YOBS_BIAS = 1 << 36
LSE_Q8_BIAS = 1 << 24


def derive_salts_fp4(
    salt_seed: bytes,
    dom_id: int,
    count: int,
    *,
    B=None,
    return_dev: bool = False,
):
    """Derive `count` independent 256-bit salts in `Fp^4` from per-request CSPRNG `salt_seed` (32 bytes)
    via single-block Poseidon2 (`0.3 ms` on GPU, bit-identical between GPU and CPU)."""
    count = int(count)
    Bk = P2M._p2_backend(B)
    is_gpu = getattr(Bk, "name", "") == "cupy"
    if count <= 0:
        return Bk.xp.zeros((0, 4), dtype=Bk.xp.uint64) if (is_gpu and return_dev) else np.zeros((0, 4), dtype=np.uint64)
    seed_b = bytes(salt_seed)
    if len(seed_b) != 32:
        raise ValueError("salt_seed must be 32 bytes")
    s4 = [int.from_bytes(seed_b[8 * i:8 * i + 8], "little") % P for i in range(4)]
    if is_gpu:
        xp = Bk.xp
        st = xp.zeros((12, count), dtype=xp.uint64)
        for j in range(4):
            st[j, :] = xp.uint64(s4[j])
        st[4, :] = xp.arange(count, dtype=xp.uint64)
        st[10, :] = xp.uint64(int(dom_id) % P)
        st[11, :] = xp.uint64(P2M.TAG_DRAW)
        out = xp.ascontiguousarray(PS.permute(st, Bk, trace=False)[:4, :].T)
        return out if return_dev else out.get()
    st_np = np.zeros((12, count), dtype=np.uint64)
    for j in range(4):
        st_np[j, :] = np.uint64(s4[j])
    st_np[4, :] = np.arange(count, dtype=np.uint64)
    st_np[10, :] = np.uint64(int(dom_id) % P)
    st_np[11, :] = np.uint64(P2M.TAG_DRAW)
    out_np = np.asarray(Bk.tonumpy(PS.permute(Bk.asarray(st_np), Bk, trace=False)), dtype=np.uint64)
    return np.ascontiguousarray(out_np[:4, :].T)


def exact_floor_log2_ratio_np(safe_mx_f64: np.ndarray, max_mag: int) -> np.ndarray:
    """Exact `floor(log2(max_mag / safe_mx))` via IEEE-754 `frexp` + `ldexp` (bit-identical to GPU)."""
    _, m_exp = np.frexp(safe_mx_f64)
    k_top = int(math.floor(math.log2(float(max_mag)))) + 1
    e = k_top - m_exp.astype(np.int64)
    e = np.where(np.ldexp(safe_mx_f64, e.astype(np.int32)) > float(max_mag), e - 1, e)
    e = np.where(np.ldexp(safe_mx_f64, (e + 1).astype(np.int32)) <= float(max_mag), e + 1, e)
    return e


DYN_MAX_QUANT_MAG = 8191    # 2^13 - 1 -> unique canonical window [4096, 8191] (2 * 4096 = 8192 > 8191!)
DYN_QRAW_MAX_MAG = 4095     # 2^12 - 1 -> unique canonical window [2048, 4095] (2 * 2048 = 4096 > 4095!)


def quantize_rows_dyadic(
    mat_f32: np.ndarray,
    width_pad: int,
    *,
    max_mag: int = DYN_MAX_QUANT_MAG,
    min_exp: int = -24,
    max_exp: int = 24,
) -> tuple[np.ndarray, np.ndarray]:
    """Row-wise canonical dyadic quantization `(N, d_real)` -> `(q_i16[N, width_pad], exp_signed[N])`.
    Guarantees the strict two-sided canonical-scale invariant: `|q[r, j]| <= max_mag` everywhere,
    and either `exp[r] == max_exp` or `max_j |q[r, j]| >= (max_mag + 1) // 2` (`2 * min_mag > max_mag`,
    so no physical vector admits two canonical exponents)."""
    N, d_real = mat_f32.shape
    mf32 = np.asarray(mat_f32, dtype=np.float32)
    mx = np.max(np.abs(mf32), axis=1).astype(np.float64) if d_real > 0 else np.zeros(N, dtype=np.float64)
    nz = mx > 1e-12
    safe_mx = np.where(nz, mx, 1.0)
    exp_v = np.where(
        nz,
        np.clip(exact_floor_log2_ratio_np(safe_mx, max_mag), min_exp, max_exp),
        max_exp,
    ).astype(np.int64)
    sc = np.where(nz, np.ldexp(1.0, exp_v.astype(np.int32)), 0.0)[:, None]
    q = np.rint(mf32.astype(np.float64) * sc).astype(np.int64)
    min_canon = (max_mag + 1) // 2
    if d_real > 0:
        over = np.max(np.abs(q), axis=1) > max_mag
        if np.any(over):
            exp_v = np.where(over, np.maximum(min_exp, exp_v - 1), exp_v)
            sc = np.where(nz, np.ldexp(1.0, exp_v.astype(np.int32)), 0.0)[:, None]
            q = np.rint(mf32.astype(np.float64) * sc).astype(np.int64)
        under = nz & (exp_v < max_exp) & (np.max(np.abs(q), axis=1) < min_canon)
        if np.any(under):
            exp_v = np.where(under, exp_v + 1, exp_v)
            sc = np.where(nz, np.ldexp(1.0, exp_v.astype(np.int32)), 0.0)[:, None]
            q = np.rint(mf32.astype(np.float64) * sc).astype(np.int64)
    out = np.zeros((N, width_pad), dtype=np.int16)
    out[:, :d_real] = np.clip(q, -max_mag, max_mag).astype(np.int16)
    return out, exp_v


@dataclass(frozen=True)
class FullInferenceEnvelope:
    """Public capacity envelope determining the static `circuit_root` — ZERO architecture / tokenizer secrets!"""
    menv: FMC.ModelEnvelope = field(default_factory=FMC.ModelEnvelope)
    tok_bits: int = 10              # supports up to 2^tok_bits - 64 total tokens (e.g. 10->960, 12->4032)
    t_pad: int = 512                # causal KV capacity (multiple of KV_PAGE_TOKS = 16)
    max_q_heads: int = 64           # max query heads per layer packed into LSE leaf (multiple of 32)
    trace_tree_depth: int = 20      # 4 quadrants of 2^(D_T - 2) leaves each
    dfa_tree_depth: int = 18
    dfa_state_bits: int = 2
    # `m_emb` MUST equal `t_pad` (100% position-by-position `sp_tok -> EMB` binding across `[0, n_exec)`);
    # `m_attn` & `m_mlp` split 50/50 between prefill & decode strata!
    m_emb: int = 512
    m_attn: int = 8
    m_mlp: int = 16
    m_gen: int = 16
    max_dfa_vis: int = 32           # deterministic 100%-step JSON Schema DFA capacity across visible+stop tokens
    hist_blocks: int = 8            # private multi-turn history capacity in `St_prev`/`St_new` (8 * 8 = 64 tokens; configurable)
    max_layers: int = 64            # private per-layer descriptor table capacity (`DOM_MOE_LAYER` leaves)

    def __post_init__(self):
        if self.t_pad < KV_PAGE_TOKS or self.t_pad % KV_PAGE_TOKS != 0 or (self.t_pad & (self.t_pad - 1)) != 0:
            raise ValueError(f"t_pad must be a power of 2 >= {KV_PAGE_TOKS}, got {self.t_pad}")
        if self.m_emb != self.t_pad:
            raise ValueError(f"m_emb={self.m_emb} must equal t_pad={self.t_pad} for 100% position-by-position EMB binding")
        if self.max_q_heads < 32 or self.max_q_heads % 32 != 0:
            raise ValueError(f"max_q_heads must be a multiple of 32, got {self.max_q_heads}")
        if self.hist_blocks < 1:
            raise ValueError(f"hist_blocks must be >= 1, got {self.hist_blocks}")
        for nm, v in (
            ("m_emb", self.m_emb), ("m_attn", self.m_attn),
            ("m_mlp", self.m_mlp), ("m_gen", self.m_gen), ("max_dfa_vis", self.max_dfa_vis),
        ):
            if v < 2 or v % 2 != 0:
                raise ValueError(f"{nm}={v} must be an even integer >= 2")

    @property
    def n_st_anchor_blocks(self) -> int:
        return 4 + self.hist_blocks

    @property
    def n_kv_pages_max(self) -> int:
        return self.t_pad // KV_PAGE_TOKS

    @property
    def n_state_blocks(self) -> int:
        # 3 full vectors (h_in, h_mid, o_attn) + 2 meta/salt blocks
        return 3 * self.menv.n_vec_data_blocks + 2

    @property
    def n_amlp_blocks(self) -> int:
        return self.menv.n_vec_data_blocks + 2

    @property
    def n_kv_page_words(self) -> int:
        # 16 tokens * 2 (K, V) * head_dim_max scalars / 4 per word
        return (KV_PAGE_TOKS * 2 * self.menv.head_dim_max) // 4

    @property
    def n_kv_page_blocks(self) -> int:
        return (self.n_kv_page_words // P2M.WORDS_PER_PERM) + 2

    @property
    def n_hd_pad(self) -> int:
        # Padded to multiple of 32 (`8` packed i15 words = 1 Poseidon2 sponge block)
        return max(32, ((self.menv.head_dim_max + 31) // 32) * 32)

    @property
    def n_hd_words(self) -> int:
        return self.n_hd_pad // 4

    @property
    def n_qlse_blocks(self) -> int:
        # Pre-committed `q_raw_hd[n_hd_pad]` + 2 metadata/salt blocks (incl. `eqr_b` and `lse_q8`)
        return (self.n_hd_words // P2M.WORDS_PER_PERM) + 2

    @property
    def n_kraw_blocks(self) -> int:
        # Pre-committed `k_raw_hd[n_hd_pad]` + 2 metadata/salt blocks (incl. `ekr_b`)
        return (self.n_hd_words // P2M.WORDS_PER_PERM) + 2

    @property
    def n_lse_blocks(self) -> int:
        return self.n_qlse_blocks

    @property
    def n_gen_leaf_blocks(self) -> int:
        return 2


def hash_token_seq(tokens: list[int]) -> bytes:
    buf = b"".join(struct.pack("<I", int(t)) for t in tokens)
    return hashlib.blake2b(buf, digest_size=32, person=b"FPN3-TOKS-v1\x00\x00\x00\x00").digest()


def encode_state_anchor_words(
    st_prev_fp4: tuple[int, int, int, int],
    model_id_fp4: tuple[int, int, int, int],
    trace_root_fp4: tuple[int, int, int, int],
    dfa_root_fp4: tuple[int, int, int, int],
    *,
    req_horner_digest_fp2: tuple[int, int],
    vis_horner_digest_fp2: tuple[int, int],
    n_req: int,
    n_vis: int,
    finish_reason: int,
    max_tokens: int,
    temperature_scaled: int,
    top_p_scaled: int,
    dfa_active: int,
    hist_blocks: int = 8,
    next_hist_tokens: list[int] | None = None,
    next_hist_salt_fp4: np.ndarray | tuple[int, int, int, int] | None = None,
) -> np.ndarray:
    """Encode `(4 + hist_blocks) * 8` sponge words for `St_new`, binding ALL public transcript
    anchors PLUS salted private multi-turn `next_hist_tokens = hist || req || cot || vis || stop`."""
    nh_toks = [] if next_hist_tokens is None else [int(x) for x in next_hist_tokens]
    max_nh = hist_blocks * P2M.WORDS_PER_PERM
    if len(nh_toks) > max_nh:
        raise ValueError("context_capacity_exceeded")
    salt4 = (
        FMC.random_salt_fp4(1)[0]
        if next_hist_salt_fp4 is None
        else np.asarray(next_hist_salt_fp4, dtype=np.uint64).reshape(4) % np.uint64(P)
    )
    words = np.zeros((4 + hist_blocks) * P2M.WORDS_PER_PERM, dtype=np.uint64)
    words[0:4] = np.array([int(x) % P for x in st_prev_fp4], dtype=np.uint64)
    words[4:8] = np.array([int(x) % P for x in model_id_fp4], dtype=np.uint64)
    words[8:12] = np.array([int(x) % P for x in trace_root_fp4], dtype=np.uint64)
    words[12:16] = np.array([int(x) % P for x in dfa_root_fp4], dtype=np.uint64)
    words[16] = np.uint64(int(req_horner_digest_fp2[0]) % P)
    words[17] = np.uint64(int(req_horner_digest_fp2[1]) % P)
    words[18] = np.uint64(int(vis_horner_digest_fp2[0]) % P)
    words[19] = np.uint64(int(vis_horner_digest_fp2[1]) % P)
    words[20] = np.uint64(int(n_req) % P)
    words[21] = np.uint64(int(n_vis) % P)
    words[22] = np.uint64(int(finish_reason) % P)
    words[23] = np.uint64(int(max_tokens) % P)
    words[24] = np.uint64(int(temperature_scaled) % P)
    words[25] = np.uint64(int(top_p_scaled) % P)
    words[26] = np.uint64(int(dfa_active) & 1)
    words[27] = np.uint64(len(nh_toks) % P)
    words[28:32] = salt4
    for i, tk in enumerate(nh_toks):
        words[32 + i] = np.uint64((int(tk) + 1) % P)
    return words


def compute_st_new_fp4(
    st_prev_fp4: tuple[int, int, int, int],
    model_id_fp4: tuple[int, int, int, int],
    trace_root_fp4: tuple[int, int, int, int],
    dfa_root_fp4: tuple[int, int, int, int],
    *,
    req_horner_digest_fp2: tuple[int, int],
    vis_horner_digest_fp2: tuple[int, int],
    n_req: int,
    n_vis: int,
    finish_reason: int,
    max_tokens: int,
    temperature_scaled: int,
    top_p_scaled: int,
    dfa_active: int,
    hist_blocks: int = 8,
    next_hist_tokens: list[int] | None = None,
    next_hist_salt_fp4: np.ndarray | tuple[int, int, int, int] | None = None,
    return_words: bool = False,
    B=None,
):
    """Compute exact 4×Fp salted `St_new` (and optionally return its preimage `words` for `FullInferenceWitness` / `state_blob`)."""
    words = encode_state_anchor_words(
        st_prev_fp4, model_id_fp4, trace_root_fp4, dfa_root_fp4,
        req_horner_digest_fp2=req_horner_digest_fp2, vis_horner_digest_fp2=vis_horner_digest_fp2,
        n_req=n_req, n_vis=n_vis, finish_reason=finish_reason, max_tokens=max_tokens,
        temperature_scaled=temperature_scaled, top_p_scaled=top_p_scaled, dfa_active=dfa_active,
        hist_blocks=hist_blocks, next_hist_tokens=next_hist_tokens, next_hist_salt_fp4=next_hist_salt_fp4,
    )
    dig, _ = P2M.sponge_hash_words(words, domain=DOM_STATE_ANCHOR, B=B)
    fp4 = tuple(int(x) for x in dig)
    return (fp4, words) if return_words else fp4


@dataclass
class FullInferenceStatement:
    """Public statement for `LLM_INFERENCE_V2` (`v3.0`) — ZERO `eos_id`, ZERO architecture fields!"""
    challenge_mode: int                          # 0 = NI, 1 = ExtSeed
    model_id: tuple[int, int, int, int]
    trace_root: tuple[int, int, int, int]
    dfa_root: tuple[int, int, int, int]
    st_prev: bytes                               # 32 bytes
    st_new: bytes                                # 32 bytes
    nonce_c: bytes                               # 16..32 bytes
    nonce_s: bytes                               # 16..32 bytes
    req_tokens: list[int]
    vis_tokens: list[int]
    finish_reason: int                           # 0 = stop, 1 = length, 2 = tool_use
    max_tokens: int
    temperature_scaled: int = 65536
    top_p_scaled: int = 996147
    dfa_active: int = 0
    dfa_init_state: int = 0
    c_ext: bytes = field(default_factory=lambda: bytes(32))

    N_PUBLIC_VALS = 38

    @staticmethod
    def _root_bytes(r4: tuple[int, int, int, int]) -> bytes:
        return b"".join(struct.pack("<Q", int(x) % P) for x in r4)

    @staticmethod
    def _bytes32_to_fp4(b32: bytes) -> tuple[int, int, int, int]:
        raw = bytes(b32)
        if len(raw) != 32:
            raise ValueError(f"expected 32-byte anchor, got {len(raw)}")
        return tuple(int.from_bytes(raw[8 * i:8 * i + 8], "little") % P for i in range(4))

    def st_prev_fp4(self) -> tuple[int, int, int, int]:
        return self._bytes32_to_fp4(self.st_prev)

    def st_new_fp4(self) -> tuple[int, int, int, int]:
        return self._bytes32_to_fp4(self.st_new)

    def req_digest_fp2(self) -> tuple[int, int]:
        d = hash_token_seq(self.req_tokens)
        return (int.from_bytes(d[0:8], "little") % P, int.from_bytes(d[8:16], "little") % P)

    def vis_digest_fp2(self) -> tuple[int, int]:
        d = hash_token_seq(self.vis_tokens)
        return (int.from_bytes(d[0:8], "little") % P, int.from_bytes(d[8:16], "little") % P)

    def _commitment_fields(self) -> bytes:
        return b"".join([
            self._root_bytes(self.model_id),
            self._root_bytes(self.trace_root),
            self._root_bytes(self.dfa_root),
            bytes(self.st_prev),
            bytes(self.st_new),
        ])

    def _response_fields(self) -> bytes:
        return b"".join([
            struct.pack("<I", len(self.req_tokens)), hash_token_seq(self.req_tokens),
            struct.pack("<I", len(self.vis_tokens)), hash_token_seq(self.vis_tokens),
            struct.pack("<BIIIQQ", self.finish_reason, self.max_tokens, self.dfa_active,
                        self.dfa_init_state, self.temperature_scaled, self.top_p_scaled),
        ])

    def expected_ni_nonce_s(self) -> bytes:
        return derive_ni_nonce_s(self)

    def pre_commit_core(self) -> bytes:
        if self.challenge_mode == 0 and bytes(self.nonce_s) != self.expected_ni_nonce_s():
            raise ValueError("NI mode requires deterministic trace-bound nonce_s")
        return b"".join([
            b"FPN3-PRE-v1\x00",
            struct.pack("<B", self.challenge_mode),
            self._commitment_fields(),
            struct.pack("<H", len(self.nonce_c)), bytes(self.nonce_c),
            struct.pack("<H", len(self.nonce_s)), bytes(self.nonce_s),
            self._response_fields(),
        ])

    def c_pre(self) -> bytes:
        return hashlib.blake2b(self.pre_commit_core(), digest_size=32, person=b"FPN3-CPRE-v1\x00\x00\x00\x00").digest()

    def spot_seed_bytes(self) -> bytes:
        c_ext_b = bytes(self.c_ext) if self.challenge_mode == 1 else b""
        return hashlib.blake2b(self.c_pre() + c_ext_b, digest_size=32, person=b"FPN3-SPOT-v1\x00\x00\x00\x00").digest()

    def spot_seed_fp4(self) -> tuple[int, int, int, int]:
        sb = self.spot_seed_bytes()
        return tuple(int.from_bytes(sb[8 * i:8 * i + 8], "little") % P for i in range(4))

    def public_vals(self) -> list[int]:
        """Exact 38 canonical `Fp` public scalars — ZERO `eos_id`, ZERO architecture parameters!"""
        ss = self.spot_seed_fp4()
        stp = self.st_prev_fp4()
        stn = self.st_new_fp4()
        rd2 = self.req_digest_fp2()
        vd2 = self.vis_digest_fp2()
        return [
            int(self.model_id[0]) % P, int(self.model_id[1]) % P,
            int(self.model_id[2]) % P, int(self.model_id[3]) % P,
            int(self.trace_root[0]) % P, int(self.trace_root[1]) % P,
            int(self.trace_root[2]) % P, int(self.trace_root[3]) % P,
            int(ss[0]) % P, int(ss[1]) % P, int(ss[2]) % P, int(ss[3]) % P,
            int(self.dfa_root[0]) % P, int(self.dfa_root[1]) % P,
            int(self.dfa_root[2]) % P, int(self.dfa_root[3]) % P,
            int(stp[0]) % P, int(stp[1]) % P, int(stp[2]) % P, int(stp[3]) % P,
            int(stn[0]) % P, int(stn[1]) % P, int(stn[2]) % P, int(stn[3]) % P,
            int(rd2[0]) % P, int(rd2[1]) % P,
            int(vd2[0]) % P, int(vd2[1]) % P,
            len(self.req_tokens),
            len(self.vis_tokens),
            int(self.finish_reason) % P,
            int(self.max_tokens) % P,
            int(self.temperature_scaled) % P,
            int(self.top_p_scaled) % P,
            int(self.dfa_active) & 1,
            int(self.dfa_init_state) % P,
            int(self.challenge_mode) & 1,
            0,
        ]

    def public_seqs(self) -> list[list[int]]:
        return [
            [int(t) % P for t in self.req_tokens],
            [int(t) % P for t in self.vis_tokens],
        ]

    def public_inputs_bytes(self) -> bytes:
        return R2.encode_public_inputs(self.public_vals(), self.public_seqs())

    def canonical_bytes(self) -> bytes:
        if self.challenge_mode not in (0, 1):
            raise ValueError(f"challenge_mode must be 0 or 1, got {self.challenge_mode}")
        exp_len = 32 if self.challenge_mode == 1 else 0
        if len(self.c_ext) != exp_len:
            raise ValueError(f"c_ext length must be {exp_len} for challenge_mode={self.challenge_mode}")
        return self.pre_commit_core() + bytes(self.c_ext) + self.public_inputs_bytes()

    def digest(self) -> bytes:
        return R2.stmt_digest(self.canonical_bytes())


def derive_ni_nonce_s(stmt: FullInferenceStatement) -> bytes:
    return hashlib.blake2b(
        stmt._commitment_fields() + bytes(stmt.nonce_c) + stmt._response_fields(),
        digest_size=32, person=b"FPN3-NI-NS-v1\x00\x00\x00",
    ).digest()


def encode_state_leaf_words_batch(
    env: FullInferenceEnvelope,
    leaf_indices: np.ndarray,    # (N,) int64
    tok_pos: np.ndarray,         # (N,) int64
    layers: np.ndarray,          # (N,) int64
    h_in_i16: np.ndarray,        # (N, k_tile) int16
    h_mid_i16: np.ndarray,       # (N, k_tile) int16
    o_attn_i16: np.ndarray,      # (N, k_tile) int16
    ehin_b: np.ndarray,          # (N,) int64
    ehmid_b: np.ndarray,         # (N,) int64
    eo_b: np.ndarray,            # (N,) int64
    n_exec: int,
    n_layers: int,
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    N = len(leaf_indices)
    n_vw = env.menv.n_vec_data_blocks * P2M.WORDS_PER_PERM
    out = np.zeros((N, env.n_state_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    out[:, 0:n_vw] = FMC.pack4_i15_2d(h_in_i16)
    out[:, n_vw:2 * n_vw] = FMC.pack4_i15_2d(h_mid_i16)
    out[:, 2 * n_vw:3 * n_vw] = FMC.pack4_i15_2d(o_attn_i16)
    b0 = 3 * n_vw
    out[:, b0 + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 1] = tok_pos.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 2] = layers.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 3] = ehin_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 4] = ehmid_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 5] = eo_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 6] = np.uint64(int(n_exec) % P)
    out[:, b0 + 7] = np.uint64(int(n_layers) % P)
    out[:, b0 + 8:b0 + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_amlp_leaf_words_batch(
    env: FullInferenceEnvelope,
    leaf_indices: np.ndarray,    # (N,) int64
    tok_pos: np.ndarray,         # (N,) int64
    layers: np.ndarray,          # (N,) int64
    k_chunks: np.ndarray,        # (N,) int64
    a_i16: np.ndarray,           # (N, k_tile) int16
    ea_b: np.ndarray,            # (N,) int64
    s_k_down: int,
    salts_fp4: np.ndarray,       # (N, 4) uint64
    *,
    slot_ids: np.ndarray | None = None,  # optional MoE slot id (0..7 routed, 8 shared/dense); 0 for legacy dense
) -> np.ndarray:
    N = len(leaf_indices)
    n_vw = env.menv.n_vec_data_blocks * P2M.WORDS_PER_PERM
    out = np.zeros((N, env.n_amlp_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    out[:, :n_vw] = FMC.pack4_i15_2d(a_i16)
    b0 = n_vw
    out[:, b0 + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 1] = tok_pos.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 2] = layers.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 3] = k_chunks.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 4] = ea_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 5] = np.uint64(int(s_k_down) % P)
    if slot_ids is not None:
        out[:, b0 + 6] = np.asarray(slot_ids, dtype=np.uint64) % np.uint64(P)
    out[:, b0 + 8:b0 + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_kv_page_words_batch(
    env: FullInferenceEnvelope,
    leaf_indices: np.ndarray,    # (N,) int64
    pages: np.ndarray,           # (N,) int64
    layers: np.ndarray,          # (N,) int64
    kv_heads: np.ndarray,        # (N,) int64
    k_page_i16: np.ndarray,      # (N, 16, head_dim_max) int16
    v_page_i16: np.ndarray,      # (N, 16, head_dim_max) int16
    ek_b: np.ndarray,            # (N,) int64
    ev_b: np.ndarray,            # (N,) int64
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    N = len(leaf_indices)
    n_kw = env.n_kv_page_words
    out = np.zeros((N, env.n_kv_page_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    # Interleave per-token (K[tau], V[tau]) -> (N, 16 * 2 * head_dim_max)
    kv_inter = np.concatenate([k_page_i16, v_page_i16], axis=2).reshape(N, KV_PAGE_TOKS * 2 * env.menv.head_dim_max)
    out[:, :n_kw] = FMC.pack4_i15_2d(kv_inter)
    b0 = n_kw
    out[:, b0 + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 1] = pages.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 2] = layers.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 3] = kv_heads.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 4] = ek_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 5] = ev_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 8:b0 + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_qlse_leaf_words_batch(
    env: FullInferenceEnvelope,
    leaf_indices: np.ndarray,    # (N,) int64
    tok_pos: np.ndarray,         # (N,) int64
    layers: np.ndarray,          # (N,) int64
    q_heads: np.ndarray,         # (N,) int64
    q_raw_hd_i16: np.ndarray,    # (N, head_dim_max) int16
    eqr_b: np.ndarray,           # (N,) int64
    lse_q8: np.ndarray,          # (N,) int64
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    """Encode pre-challenge `Q_LSE(t, l, q_hd)` leaf committing ALL `head_dim_max` coords of `q_raw_hd`, `eqr_b`, & `lse_q8`."""
    N = len(leaf_indices)
    hd_pad = env.n_hd_pad
    n_hw = env.n_hd_words
    out = np.zeros((N, env.n_qlse_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    q_pad = np.zeros((N, hd_pad), dtype=np.int16)
    q_pad[:, :q_raw_hd_i16.shape[1]] = q_raw_hd_i16
    out[:, :n_hw] = FMC.pack4_i15_2d(q_pad)
    b0 = n_hw
    out[:, b0 + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 1] = tok_pos.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 2] = layers.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 3] = q_heads.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 4] = eqr_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 5] = (lse_q8 + LSE_Q8_BIAS).astype(np.uint64) % np.uint64(P)
    out[:, b0 + 8:b0 + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_kraw_leaf_words_batch(
    env: FullInferenceEnvelope,
    leaf_indices: np.ndarray,    # (N,) int64
    tok_pos: np.ndarray,         # (N,) int64
    layers: np.ndarray,          # (N,) int64
    kv_heads: np.ndarray,        # (N,) int64
    k_raw_hd_i16: np.ndarray,    # (N, head_dim_max) int16
    ekr_b: np.ndarray,           # (N,) int64
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    """Encode pre-challenge `K_RAW(t, l, kv_hd)` leaf committing ALL `head_dim_max` coords of `k_raw_hd` & `ekr_b`."""
    N = len(leaf_indices)
    hd_pad = env.n_hd_pad
    n_hw = env.n_hd_words
    out = np.zeros((N, env.n_kraw_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    k_pad = np.zeros((N, hd_pad), dtype=np.int16)
    k_pad[:, :k_raw_hd_i16.shape[1]] = k_raw_hd_i16
    out[:, :n_hw] = FMC.pack4_i15_2d(k_pad)
    b0 = n_hw
    out[:, b0 + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 1] = tok_pos.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 2] = layers.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 3] = kv_heads.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 4] = ekr_b.astype(np.uint64) % np.uint64(P)
    out[:, b0 + 8:b0 + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_gen_leaf_words_batch(
    leaf_indices: np.ndarray,    # (N,) int64
    g_indices: np.ndarray,       # (N,) int64
    gen_steps: np.ndarray,       # (N,) int64
    gen_toks: np.ndarray,        # (N,) int64
    logits_q8: np.ndarray,       # (N,) int64
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    N = len(leaf_indices)
    out = np.zeros((N, 16), dtype=np.uint64)
    out[:, 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, 1] = g_indices.astype(np.uint64) % np.uint64(P)
    out[:, 2] = gen_steps.astype(np.uint64) % np.uint64(P)
    out[:, 3] = gen_toks.astype(np.uint64) % np.uint64(P)
    out[:, 4] = (logits_q8 + YOBS_BIAS).astype(np.uint64) % np.uint64(P)
    out[:, 8:12] = salts_fp4 % np.uint64(P)
    return out


@dataclass
class FullTraceCommitment:
    """Complete 4-quadrant salted Poseidon2 `trace_root` commitment for one LLM response."""
    env: FullInferenceEnvelope
    n_exec: int
    n_prompt: int
    n_gen: int
    n_layers: int
    n_q_heads: int
    n_kv_heads: int
    s_k_down: int
    salt_seed: bytes
    # Quadrant (0, 0): State(t, l) for t in [0, n_exec), l in [0, L]
    h_in_i16: np.ndarray         # (n_exec, L + 1, k_tile) int16
    h_mid_i16: np.ndarray        # (n_exec, L + 1, k_tile) int16
    o_attn_i16: np.ndarray       # (n_exec, L + 1, k_tile) int16
    ehin_b: np.ndarray           # (n_exec, L + 1) int64
    ehmid_b: np.ndarray          # (n_exec, L + 1) int64
    eo_b: np.ndarray             # (n_exec, L + 1) int64
    state_salts: np.ndarray      # (n_exec, L + 1, 4) uint64
    # Post-norm & raw Q/K/V/gate/up/down float or quantized intermediates kept on prover for witness opening
    x_attn_i16: np.ndarray       # (n_exec, L, k_tile) int16
    x_mlp_i16: np.ndarray        # (n_exec, L, k_tile) int16
    q_raw_i16: np.ndarray        # (n_exec, L, n_q_heads, head_dim_max) int16 — PRE-COMMITTED IN `Q_LSE`!
    eqr_b: np.ndarray            # (n_exec, L, n_q_heads) int64 — PRE-COMMITTED IN `Q_LSE`!
    k_raw_i16: np.ndarray        # (n_exec, L, n_kv_heads, head_dim_max) int16 — PRE-COMMITTED IN `K_RAW`!
    ekr_b: np.ndarray            # (n_exec, L, n_kv_heads) int64 — PRE-COMMITTED IN `K_RAW`!
    q_raw_f32: np.ndarray        # (n_exec, L, d_q) float32
    k_raw_f32: np.ndarray        # (n_exec, L, d_kv) float32
    v_raw_f32: np.ndarray        # (n_exec, L, d_kv) float32
    o_proj_f32: np.ndarray       # (n_exec, L, d_model) float32
    x_final_i16: np.ndarray      # (n_gen, k_tile) int16
    # Quadrant (1, 0): KV pages `[0 .. quarter//2)` & K_RAW `[quarter//2 .. quarter)`
    k_pages_i16: np.ndarray      # (n_kv_pages_max, L, n_kv_heads, 16, head_dim_max) int16
    v_pages_i16: np.ndarray      # (n_kv_pages_max, L, n_kv_heads, 16, head_dim_max) int16
    ek_b: np.ndarray             # (L, n_kv_heads) int64
    ev_b: np.ndarray             # (L, n_kv_heads) int64
    kv_salts: np.ndarray         # (n_kv_pages_max, L, n_kv_heads, 4) uint64
    kraw_salts: np.ndarray       # (n_exec, L, n_kv_heads, 4) uint64
    q_post_i16: np.ndarray       # (n_exec, L, n_q_heads, head_dim_max) int16
    # Quadrant (1, 1): Q_LSE(t, l, q_hd) `[0 .. quarter//2)` & Gen(g) `[quarter//2 .. quarter)`
    lse_q8: np.ndarray           # (n_exec, L, n_q_heads) int64
    qlse_salts: np.ndarray       # (n_exec, L, n_q_heads, 4) uint64
    gen_steps: np.ndarray        # (n_gen,) int64
    gen_toks: np.ndarray         # (n_gen,) int64
    gen_logits_q8: np.ndarray    # (n_gen,) int64
    gen_salts: np.ndarray        # (n_gen, 4) uint64
    tree: P2M.Poseidon2Tree
    # Quadrant (0, 1): slot-indexed FFN intermediates `a(t, l, slot, c)` (`llm_v3_moe.unified_amlp_leaf_idx`)
    uni_a_q: np.ndarray | None = None        # (n_exec, L, 9, s_k_max * k_tile) int16
    uni_ea_b: np.ndarray | None = None       # (n_exec, L, 9) int64 (88 = empty / all-zero slot)
    uni_a_salts: np.ndarray | None = None    # (n_exec, L, 9, s_k_max, 4) uint64
    x_mlp_f32: np.ndarray | None = None      # (n_exec, L, d_model) float32 engine post-norm FFN input
    ffn_ids: list | None = None              # per layer (n_exec, top_k) engine-chosen experts (ascending, -1 = none)
    ffn_cheat: dict | None = None            # self-consistent degraded FFN engine (cheat matrices only)
    mc_ref: object | None = None             # the committed model (lazy FFN records)
    moe_rec: object | None = None            # lazy `(t, l) -> FFN record` (`unified_trace._LazyRec`)
    lse_log2_layers: list | None = None

    @property
    def trace_root(self) -> tuple[int, int, int, int]:
        return tuple(int(x) for x in self.tree.root)

    @property
    def quarter(self) -> int:
        return 1 << (self.env.trace_tree_depth - 2)

    def state_leaf_idx(self, t: int, l: int) -> int:
        return int(t) * (self.n_layers + 1) + int(l)

    def kv_page_leaf_idx(self, p: int, l: int, kv_hd: int) -> int:
        return 2 * self.quarter + (int(p) * self.n_layers + int(l)) * self.n_kv_heads + int(kv_hd)

    def kraw_leaf_idx(self, t: int, l: int, kv_hd: int) -> int:
        return 2 * self.quarter + (self.quarter // 2) + (int(t) * self.n_layers + int(l)) * self.n_kv_heads + int(kv_hd)

    def qlse_leaf_idx(self, t: int, l: int, q_hd: int) -> int:
        return 3 * self.quarter + (int(t) * self.n_layers + int(l)) * self.n_q_heads + int(q_hd)

    def gen_leaf_idx(self, g: int) -> int:
        return 3 * self.quarter + (self.quarter // 2) + int(g)

    def open_state(self, t: int, l: int) -> dict:
        idx = self.state_leaf_idx(t, l)
        sibs, dirs = self.tree.open(idx)
        return {
            "leaf_idx": idx, "t": int(t), "l": int(l),
            "h_in": self.h_in_i16[t, l].astype(np.int64),
            "h_mid": self.h_mid_i16[t, l].astype(np.int64),
            "o_attn": self.o_attn_i16[t, l].astype(np.int64),
            "ehin_b": int(self.ehin_b[t, l]),
            "ehmid_b": int(self.ehmid_b[t, l]),
            "eo_b": int(self.eo_b[t, l]),
            "salt": self.state_salts[t, l],
            "siblings": sibs, "dir_bits": dirs,
        }

    def open_kv_page(self, p: int, l: int, kv_hd: int) -> dict:
        idx = self.kv_page_leaf_idx(p, l, kv_hd)
        sibs, dirs = self.tree.open(idx)
        return {
            "leaf_idx": idx, "p": int(p), "l": int(l), "kv_hd": int(kv_hd),
            "k_page": self.k_pages_i16[p, l, kv_hd].astype(np.int64),
            "v_page": self.v_pages_i16[p, l, kv_hd].astype(np.int64),
            "ek_b": int(self.ek_b[l, kv_hd]),
            "ev_b": int(self.ev_b[l, kv_hd]),
            "salt": self.kv_salts[p, l, kv_hd],
            "siblings": sibs, "dir_bits": dirs,
        }

    def open_kraw(self, t: int, l: int, kv_hd: int) -> dict:
        idx = self.kraw_leaf_idx(t, l, kv_hd)
        sibs, dirs = self.tree.open(idx)
        return {
            "leaf_idx": idx, "t": int(t), "l": int(l), "kv_hd": int(kv_hd),
            "k_raw_hd": self.k_raw_i16[t, l, kv_hd].astype(np.int64),
            "ekr_b": int(self.ekr_b[t, l, kv_hd]),
            "salt": self.kraw_salts[t, l, kv_hd],
            "siblings": sibs, "dir_bits": dirs,
        }

    def open_qlse(self, t: int, l: int, q_hd: int) -> dict:
        idx = self.qlse_leaf_idx(t, l, q_hd)
        sibs, dirs = self.tree.open(idx)
        return {
            "leaf_idx": idx, "t": int(t), "l": int(l), "q_hd": int(q_hd),
            "q_raw_hd": self.q_raw_i16[t, l, q_hd].astype(np.int64),
            "eqr_b": int(self.eqr_b[t, l, q_hd]),
            "lse_q8": int(self.lse_q8[t, l, q_hd]),
            "salt": self.qlse_salts[t, l, q_hd],
            "siblings": sibs, "dir_bits": dirs,
        }

    def open_gen(self, g: int) -> dict:
        idx = self.gen_leaf_idx(g)
        sibs, dirs = self.tree.open(idx)
        return {
            "leaf_idx": idx, "g": int(g),
            "gen_step": int(self.gen_steps[g]),
            "gen_tok": int(self.gen_toks[g]),
            "logit_q8": int(self.gen_logits_q8[g]),
            "salt": self.gen_salts[g],
            "siblings": sibs, "dir_bits": dirs,
        }
