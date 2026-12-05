# SPDX-License-Identifier: Apache-2.0
"""100% Full-Checkpoint Salted Poseidon2-Goldilocks `ModelCommitment` (`model_id`).

Commits EVERY parameter of a production Transformer checkpoint into ONE fixed-depth salted
Poseidon2 Merkle tree (`model_id = root[0..3]`), with ZERO partial-projection shortcuts and
ZERO public architecture / tokenizer leakage:
  - `DOM_W_TILE = 1`: 100% of all linear projection matrices across ALL `L` layers
    (`q_proj`, `k_proj`, `v_proj`, `o_proj`, `gate_proj`, `up_proj`, `down_proj`), tiled into
    `(t_o, k_tile)` blocks across ALL row slices AND ALL `K`-chunks (`s_k = ceil(in_dim / k_tile)`,
    covering `Qwen3-4B` `down_proj` `in_dim = 9,728` across 3 chunks with 0 column truncation!),
    using canonical maximal dyadic exponents (`4096 < max|W_i| <= 8192` when nonzero);
  - `DOM_NORM = 2`: `input_layernorm[l]` + `q_norm[l]` + `k_norm[l]`, `post_attention_layernorm[l]`,
    and terminal `final_norm` (`model.norm.weight`);
  - `DOM_ROPE = 3`: exact per-position `RoPE` `(cos_q13, sin_q13)` tables (`pos in [0, max_rope_pos)`);
  - `DOM_EMB = 4`: ALL `v_eff` full-width `embed_tokens.weight` rows (`151,936` on Qwen3);
  - `DOM_LM  = 5`: ALL `v_eff` full-width `lm_head.weight` rows (`151,936` on Qwen3);
  - `DOM_CFG = 6`: private `CFG_LEAF_IDX = (1 << weight_tree_depth) - 1` committing private model
    geometry, tile offsets, `v_eff`, PRIVATE `eos_id` & `tool_end_id` (0 model-family leak in
    `pub.bin`!), and hidden `sys_tokens`.
"""
from __future__ import annotations

import hashlib
import json
import math
import secrets
import struct
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

from ..backend.field import P
from ..circuit import poseidon2_merkle as P2M

# Strict domain-separation tags for `model_id` sponge leaves
DOM_W_TILE = 1
DOM_NORM = 2
DOM_ROPE = 3
DOM_EMB = 4
DOM_LM = 5
DOM_CFG = 6

# Projection op kinds within each Transformer layer
OP_Q = 0
OP_K = 1
OP_V = 2
OP_O = 3
OP_GATE = 4
OP_UP = 5
OP_DOWN = 6
N_LAYER_OPS = 7

FORMAT_BF16_R32 = 0
FORMAT_FP8_E4M3 = 1

SCALE_EXP_BIAS = 64     # maps signed dyadic exponent e in [-64, +63] -> [0, 127]
MAX_QUANT_MAG = 8192    # 2^13 -> fits strictly inside pack4_i15 [-16384, +16383] with headroom
ROPE_SCALE = 8192       # exact Q13 rotary cos/sin scale in [-8192, +8192]


def to_rotary_pairs(arr: np.ndarray, head_dim: int) -> np.ndarray:
    """Permute the last axis (of length `head_dim`) from Neox half-split `[re_0..re_{h/2-1}, im_0..im_{h/2-1}]`
    into adjacent pairs `[re_0, im_0, re_1, im_1, ...]` (orthogonal isomorphism: preserves norms & `<Q, K>`
    while making RoPE uniform `(2*p, 2*p+1)` for ANY `head_dim <= head_dim_max`!)."""
    a = np.asarray(arr)
    half = head_dim // 2
    out = np.empty_like(a)
    out[..., 0::2] = a[..., :half]
    out[..., 1::2] = a[..., half:]
    return out


def _yarn_get_mscale(scale: float, mscale: float = 1.0) -> float:
    return 1.0 if scale <= 1.0 else 0.1 * float(mscale) * math.log(scale) + 1.0


def rope_frequencies(cfg: dict | None, rope_dim: int, theta: float) -> tuple[np.ndarray, float, float]:
    """Exact HF `transformers` / vLLM rotary frequencies for `rope_dim` rotary coordinates.

    Returns `(inv_freq[rope_dim // 2], cos_sin_mscale, softmax_scale_mult)`:
      * default RoPE: `inv_freq = theta^(-2i/d)`, both factors `1`;
      * YaRN (`rope_scaling.rope_type|type == "yarn"`, gpt-oss / DeepSeek-V2/V3): `inv_freq` linearly ramps between
        extrapolation (`theta^(-2i/d)`) and interpolation (`/ factor`) over the `[beta_fast, beta_slow]` correction range
        of `original_max_position_embeddings` (`truncate=False` keeps the fractional bounds, as vLLM / HF do for gpt-oss);
        `cos/sin` are multiplied by `attention_factor` (default `0.1 ln(factor) + 1`, or
        `mscale(factor, mscale) / mscale(factor, mscale_all_dim)` for DeepSeek), and DeepSeek additionally multiplies the
        softmax scale by `mscale(factor, mscale_all_dim)^2`."""
    rs = (cfg or {}).get("rope_scaling") or {}
    rtype = str(rs.get("rope_type", rs.get("type", "default")) or "default")
    pos = float(theta) ** (np.arange(0, rope_dim, 2, dtype=np.float64) / float(rope_dim))
    inv_ext = 1.0 / pos
    if rtype == "default":
        return inv_ext, 1.0, 1.0
    if rtype == "linear":
        return inv_ext / float(rs["factor"]), 1.0, 1.0
    if rtype == "llama3":
        # HF `_compute_llama3_parameters` (Llama-3.1 / 3.2): piecewise wavelength-dependent scaling
        factor = float(rs["factor"])
        low_ff, high_ff = float(rs["low_freq_factor"]), float(rs["high_freq_factor"])
        old_ctx = float(rs["original_max_position_embeddings"])
        wavelen = (2.0 * math.pi) / inv_ext
        inv_l = np.where(wavelen > old_ctx / low_ff, inv_ext / factor, inv_ext)
        smooth = (old_ctx / wavelen - low_ff) / (high_ff - low_ff)
        smoothed = (1.0 - smooth) * inv_l / factor + smooth * inv_l
        is_medium = (~(wavelen < old_ctx / high_ff)) & (~(wavelen > old_ctx / low_ff))
        return np.where(is_medium, smoothed, inv_l), 1.0, 1.0
    if rtype != "yarn":
        raise NotImplementedError(f"unsupported rope_type {rtype!r}")
    factor = float(rs["factor"])
    omax = float(rs.get("original_max_position_embeddings") or (cfg or {}).get("max_position_embeddings", 4096))
    beta_fast = float(rs.get("beta_fast") or 32.0)
    beta_slow = float(rs.get("beta_slow") or 1.0)
    truncate = bool(rs.get("truncate", True))

    def _corr_dim(n_rot: float) -> float:
        return (rope_dim * math.log(omax / (n_rot * 2.0 * math.pi))) / (2.0 * math.log(float(theta)))

    lo, hi = _corr_dim(beta_fast), _corr_dim(beta_slow)
    if truncate:
        lo, hi = math.floor(lo), math.ceil(hi)
    lo, hi = max(lo, 0), min(hi, rope_dim - 1)
    if lo == hi:
        hi += 0.001
    ramp = np.clip((np.arange(rope_dim // 2, dtype=np.float64) - lo) / (hi - lo), 0.0, 1.0)
    ext_f = 1.0 - ramp
    inv = (inv_ext / factor) * (1.0 - ext_f) + inv_ext * ext_f
    mscale, mscale_all = rs.get("mscale"), rs.get("mscale_all_dim")
    att = rs.get("attention_factor")
    if att is None:
        att = (_yarn_get_mscale(factor, float(mscale)) / _yarn_get_mscale(factor, float(mscale_all))
               if (mscale and mscale_all) else _yarn_get_mscale(factor))
    sm_mult = _yarn_get_mscale(factor, float(mscale_all)) ** 2 if mscale_all else 1.0
    return inv, float(att), float(sm_mult)


ROPE_Q_MAX = (1 << 14) - 1   # |cos * mscale * ROPE_SCALE| <= 16383 (signed_i14; YaRN mscale <= 1.99 fits)


def build_rope_tables(max_rope_pos: int, head_dim_max: int, rope_dim: int, theta: float, cfg: dict | None = None,
                      rope_offset: int = 0) -> tuple[np.ndarray, np.ndarray]:
    """Committed adjacent-pair `(cos, sin) * ROPE_SCALE` tables.  Rotary pairs occupy `[rope_offset, rope_offset +
    rope_dim)`; MLA's un-rotated `qk_nope` coordinates `[0, rope_offset)` hold the exact identity (`cos = ROPE_SCALE`,
    `sin = 0`), so the in-circuit adjacent-pair RoPE check needs ZERO extra constraints for MLA."""
    inv_freq, msc, _ = rope_frequencies(cfg, rope_dim, theta)
    ang = np.arange(max_rope_pos, dtype=np.float64)[:, None] * inv_freq[None, :]
    ang = np.concatenate([ang, ang], axis=-1)
    rcos = np.zeros((max_rope_pos, head_dim_max), dtype=np.int16)
    rsin = np.zeros((max_rope_pos, head_dim_max), dtype=np.int16)
    o = int(rope_offset)
    if o + rope_dim > head_dim_max:
        raise ValueError("rope_offset + rope_dim exceeds head_dim_max")
    rcos[:, :o] = ROPE_SCALE
    rcos[:, o:o + rope_dim] = np.clip(np.rint(to_rotary_pairs(np.cos(ang), rope_dim) * (msc * ROPE_SCALE)), -ROPE_Q_MAX, ROPE_Q_MAX)
    rsin[:, o:o + rope_dim] = np.clip(np.rint(to_rotary_pairs(np.sin(ang), rope_dim) * (msc * ROPE_SCALE)), -ROPE_Q_MAX, ROPE_Q_MAX)
    return rcos, rsin


def random_salt_fp4(n: int = 1) -> np.ndarray:
    """Sample `n` independent 256-bit OS-CSPRNG salts as canonical Goldilocks `(n, 4)` uint64."""
    n = int(n)
    if n <= 0:
        return np.zeros((0, 4), dtype=np.uint64)
    total = 4 * n
    arr = np.frombuffer(secrets.token_bytes(8 * total), dtype="<u8").copy()
    bad = arr >= np.uint64(P)
    while np.any(bad):
        cnt = int(np.count_nonzero(bad))
        arr[bad] = np.frombuffer(secrets.token_bytes(8 * cnt), dtype="<u8")
        bad = arr >= np.uint64(P)
    return arr.reshape(n, 4)


def pack4_i15_2d(arr_2d: np.ndarray) -> np.ndarray:
    """Vectorized lossless 4×15-bit packing `(N, 4*M)` int16/int64 -> `(N, M)` uint64."""
    a = np.asarray(arr_2d, dtype=np.int64)
    if a.ndim != 2 or a.shape[1] % 4 != 0:
        raise ValueError(f"pack4_i15_2d expects shape (N, 4*M), got {a.shape}")
    if a.size and (int(a.min()) < -P2M.PACK_BIAS or int(a.max()) >= P2M.PACK_BIAS):
        raise ValueError(f"entries [{int(a.min())}, {int(a.max())}] exceed signed 15-bit pack bias")
    u = (a + P2M.PACK_BIAS).astype(np.uint64).reshape(a.shape[0], -1, 4)
    return (
        u[:, :, 0]
        | (u[:, :, 1] << np.uint64(15))
        | (u[:, :, 2] << np.uint64(30))
        | (u[:, :, 3] << np.uint64(45))
    )


def canonical_dyadic_quantize_2d(mat_f32: np.ndarray, *, max_mag: int = MAX_QUANT_MAG) -> tuple[np.ndarray, int]:
    """Quantize `mat_f32` under its unique maximal dyadic exponent `e` keeping `|q| <= max_mag`."""
    mx = float(np.max(np.abs(mat_f32))) if mat_f32.size else 0.0
    if mx <= 1e-12:
        return np.zeros(mat_f32.shape, dtype=np.int16), 0
    exp_i = int(math.floor(math.log2(float(max_mag) / mx)))
    exp_i = max(-32, min(31, exp_i))
    q = np.rint(mat_f32.astype(np.float64) * math.ldexp(1.0, exp_i)).astype(np.int64)
    while int(np.max(np.abs(q))) > max_mag and exp_i > -32:
        exp_i -= 1
        q = np.rint(mat_f32.astype(np.float64) * math.ldexp(1.0, exp_i)).astype(np.int64)
    return np.clip(q, -max_mag, max_mag).astype(np.int16), exp_i


def canonical_dyadic_quantize_batch_tiles(tiles_f32: np.ndarray, *, max_mag: int = MAX_QUANT_MAG) -> tuple[np.ndarray, np.ndarray]:
    """Vectorized canonical maximal-exponent quantization for `(N, T_o, K_tile)` float32 tiles.
    Returns `(tiles_i16: int16[N, T_o, K_tile], ew_signed: int64[N])`."""
    N = tiles_f32.shape[0]
    mx = np.max(np.abs(tiles_f32).reshape(N, -1), axis=1).astype(np.float64)
    nonzero = mx > 1e-12
    safe_mx = np.where(nonzero, mx, 1.0)
    exp_arr = np.where(nonzero, np.floor(np.log2(float(max_mag) / safe_mx)).astype(np.int64), 0)
    exp_arr = np.clip(exp_arr, -32, 31)
    scales = np.where(nonzero, np.ldexp(1.0, exp_arr), 0.0)[:, None, None]
    q = np.rint(tiles_f32.astype(np.float64) * scales).astype(np.int64)
    over = np.max(np.abs(q).reshape(N, -1), axis=1) > max_mag
    if np.any(over):
        exp_arr = np.where(over, np.maximum(-32, exp_arr - 1), exp_arr)
        scales = np.where(nonzero, np.ldexp(1.0, exp_arr), 0.0)[:, None, None]
        q = np.rint(tiles_f32.astype(np.float64) * scales).astype(np.int64)
    return np.clip(q, -max_mag, max_mag).astype(np.int16), exp_arr


def quantize_rmsnorm_gamma(gamma_f32: np.ndarray, width_pad: int, *, max_mag: int = MAX_QUANT_MAG) -> tuple[np.ndarray, int]:
    """Quantize RMSNorm gain `gamma_f32` (`(k_real,)`) with exact Cauchy-Schwarz outlier immunity:
    `gamma_i = round(gamma_f32 * sqrt(k_real) * 2^{e_x - 3})` so `|x_norm * 2^{e_x}| <= max_mag` ALWAYS."""
    g = np.asarray(gamma_f32, dtype=np.float64).reshape(-1)
    k_real = len(g)
    sqrt_k = math.sqrt(float(k_real))
    max_gk = max(float(np.max(np.abs(g))) * sqrt_k, 1e-6)
    e_x = min(9, int(math.floor(math.log2(float(max_mag) / max_gk))))
    e_x = max(-16, min(16, e_x))
    sc_g = sqrt_k * math.ldexp(1.0, e_x - 3)
    out = np.zeros(width_pad, dtype=np.int16)
    out[:k_real] = np.clip(np.rint(g * sc_g), -max_mag, max_mag).astype(np.int16)
    return out, e_x


@dataclass(frozen=True)
class ModelEnvelope:
    """Public capacity envelope for `model_id` — ZERO secret model architecture or tokenizer fields!"""
    t_o: int = 8
    k_tile: int = 4096
    head_dim_max: int = 128
    s_k_max: int = 3            # max K-chunks for down_proj (3 * 4096 = 12,288 >= 9,728 on Qwen3-4B!)
    weight_tree_depth: int = 20
    sys_blocks: int = 4         # up to 4 * 8 = 32 hidden system prompt tokens (expandable per profile)
    # Unified MLA capacity (`LLM_INFERENCE_V2`): max latent ranks (`kv_lora_rank`, `q_lora_rank`) verified in-circuit.
    # `0` = ONE (gated, dummy) `t_o`-row latent tile, i.e. no MLA family fits the envelope.
    mla_kv_lat_max: int = 0
    mla_q_lat_max: int = 0

    def __post_init__(self):
        if self.t_o < 4 or self.t_o % 4 != 0 or (self.t_o & (self.t_o - 1)) != 0:
            raise ValueError(f"t_o must be a power of 2 >= 4, got {self.t_o}")
        if self.k_tile < 32 or self.k_tile % 32 != 0 or (self.k_tile & (self.k_tile - 1)) != 0:
            raise ValueError(f"k_tile must be a power of 2 >= 32, got {self.k_tile}")
        if self.head_dim_max < 8 or self.head_dim_max % 32 != 0 and self.head_dim_max not in (8, 16):
            raise ValueError(f"head_dim_max must be 8, 16, or multiple of 32, got {self.head_dim_max}")
        if self.s_k_max < 1 or self.s_k_max > 8:
            raise ValueError(f"s_k_max must lie in [1, 8], got {self.s_k_max}")
        for nm, v in (("mla_kv_lat_max", self.mla_kv_lat_max), ("mla_q_lat_max", self.mla_q_lat_max)):
            if v < 0 or v % self.t_o != 0 or v > self.k_tile:
                raise ValueError(f"{nm}={v} must be a multiple of t_o in [0, k_tile]")

    def mla_lat_tiles(self, which: str) -> int:
        """Static number of latent `W_{kv,q}_a` row tiles opened per attention draw (power of two, >= 1)."""
        v = self.mla_kv_lat_max if which == "kv" else self.mla_q_lat_max
        n = max(1, v // self.t_o)
        return 1 << (n - 1).bit_length()

    @property
    def n_w_data_blocks(self) -> int:
        return (self.t_o * self.k_tile) // P2M.SCALARS_PER_PERM

    @property
    def n_w_blocks(self) -> int:
        # data blocks + 2 metadata/salt blocks
        return self.n_w_data_blocks + 2

    @property
    def n_vec_data_blocks(self) -> int:
        return self.k_tile // P2M.SCALARS_PER_PERM

    @property
    def n_row_blocks(self) -> int:
        # embed / lm_head row: k_tile packed scalars + 1 metadata/salt block
        return self.n_vec_data_blocks + 1

    @property
    def n_qk_words(self) -> int:
        # pack4_i15(q_norm[head_dim_max]) + pack4_i15(k_norm[head_dim_max]) padded to multiple of 8 words
        raw_w = (2 * self.head_dim_max) // 4
        return ((raw_w + P2M.WORDS_PER_PERM - 1) // P2M.WORDS_PER_PERM) * P2M.WORDS_PER_PERM

    @property
    def n_norm_blocks(self) -> int:
        return self.n_vec_data_blocks + (self.n_qk_words // P2M.WORDS_PER_PERM) + 2

    @property
    def n_rope_words(self) -> int:
        raw_w = (2 * self.head_dim_max) // 4
        return ((raw_w + P2M.WORDS_PER_PERM - 1) // P2M.WORDS_PER_PERM) * P2M.WORDS_PER_PERM

    @property
    def n_rope_blocks(self) -> int:
        return (self.n_rope_words // P2M.WORDS_PER_PERM) + 1

    @property
    def n_cfg_blocks(self) -> int:
        return 5 + self.sys_blocks

    @property
    def cfg_leaf_idx(self) -> int:
        return (1 << self.weight_tree_depth) - 1


def encode_w_tile_words_batch(
    menv: ModelEnvelope,
    tiles_i16: np.ndarray,       # (N, t_o, k_tile) int16
    leaf_indices: np.ndarray,    # (N,) int64
    op_kinds: np.ndarray,        # (N,) int64
    layer_indices: np.ndarray,   # (N,) int64
    row_slices: np.ndarray,      # (N,) int64
    k_chunks: np.ndarray,        # (N,) int64
    ew_biased: np.ndarray,       # (N,) int64 in [0, 127]
    format_codes: np.ndarray,    # (N,) int64
    s_k_chunks: np.ndarray,      # (N,) int64
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    """Encode `N` weight tiles into `(N, n_w_blocks * 8)` uint64 sponge words."""
    N = tiles_i16.shape[0]
    n_dw = menv.n_w_data_blocks * P2M.WORDS_PER_PERM
    out = np.zeros((N, menv.n_w_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    out[:, :n_dw] = pack4_i15_2d(tiles_i16.reshape(N, menv.t_o * menv.k_tile))
    out[:, n_dw + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 1] = op_kinds.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 2] = layer_indices.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 3] = row_slices.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 4] = k_chunks.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 5] = ew_biased.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 6] = format_codes.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 7] = s_k_chunks.astype(np.uint64) % np.uint64(P)
    out[:, n_dw + 8:n_dw + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_norm_leaf_words(
    menv: ModelEnvelope,
    leaf_idx: int,
    layer_idx: int,
    norm_kind: int,              # 0 = input_layernorm (+ qk_norm), 1 = post_attn_layernorm, 2 = final_norm
    gamma_main: np.ndarray,      # (k_tile,) int16
    e_x_biased: int,
    q_gamma: np.ndarray,         # (head_dim_max,) int16
    k_gamma: np.ndarray,         # (head_dim_max,) int16
    has_qk_norm: int,
    e_q_biased: int,
    e_k_biased: int,
    salt_fp4: np.ndarray,
) -> np.ndarray:
    n_vw = menv.n_vec_data_blocks * P2M.WORDS_PER_PERM
    n_qkw = menv.n_qk_words
    out = np.zeros(menv.n_norm_blocks * P2M.WORDS_PER_PERM, dtype=np.uint64)
    out[:n_vw] = P2M.pack4_i15(gamma_main)
    qk_cat = np.concatenate([
        np.asarray(q_gamma, dtype=np.int64).reshape(menv.head_dim_max),
        np.asarray(k_gamma, dtype=np.int64).reshape(menv.head_dim_max),
    ])
    qk_pk = P2M.pack4_i15(qk_cat)
    out[n_vw:n_vw + len(qk_pk)] = qk_pk
    b0 = n_vw + n_qkw
    out[b0 + 0] = np.uint64(int(leaf_idx) % P)
    out[b0 + 1] = np.uint64(int(layer_idx) % P)
    out[b0 + 2] = np.uint64(int(norm_kind) % P)
    out[b0 + 3] = np.uint64(int(e_x_biased) % P)
    out[b0 + 4] = np.uint64(int(has_qk_norm) & 1)
    out[b0 + 5] = np.uint64(int(e_q_biased) % P)
    out[b0 + 6] = np.uint64(int(e_k_biased) % P)
    out[b0 + 8:b0 + 12] = np.asarray(salt_fp4, dtype=np.uint64).reshape(4) % np.uint64(P)
    return out


def encode_rope_leaf_words_batch(
    menv: ModelEnvelope,
    leaf_indices: np.ndarray,    # (N,) int64
    positions: np.ndarray,       # (N,) int64
    cos_q13: np.ndarray,         # (N, head_dim_max) int16
    sin_q13: np.ndarray,         # (N, head_dim_max) int16
    salts_fp4: np.ndarray,       # (N, 4) uint64
) -> np.ndarray:
    N = len(positions)
    n_rw = menv.n_rope_words
    out = np.zeros((N, menv.n_rope_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    pk = pack4_i15_2d(np.concatenate([cos_q13, sin_q13], axis=1))
    out[:, :pk.shape[1]] = pk
    out[:, n_rw + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, n_rw + 1] = positions.astype(np.uint64) % np.uint64(P)
    out[:, n_rw + 2:n_rw + 6] = salts_fp4 % np.uint64(P)
    return out


def encode_vocab_row_words_batch(
    menv: ModelEnvelope,
    rows_i16: np.ndarray,        # (M, k_real) int16 with k_real <= k_tile
    leaf_indices: np.ndarray,    # (M,) int64
    tok_ids: np.ndarray,         # (M,) int64
    e_row_biased: int,
    salts_fp4: np.ndarray,       # (M, 4) uint64
) -> np.ndarray:
    M, k_real = rows_i16.shape
    n_vw = menv.n_vec_data_blocks * P2M.WORDS_PER_PERM
    out = np.zeros((M, menv.n_row_blocks * P2M.WORDS_PER_PERM), dtype=np.uint64)
    pad = np.zeros((M, menv.k_tile), dtype=np.int16)
    pad[:, :k_real] = rows_i16
    out[:, :n_vw] = pack4_i15_2d(pad)
    out[:, n_vw + 0] = leaf_indices.astype(np.uint64) % np.uint64(P)
    out[:, n_vw + 1] = tok_ids.astype(np.uint64) % np.uint64(P)
    out[:, n_vw + 2] = np.uint64(int(e_row_biased) % P)
    out[:, n_vw + 4:n_vw + 8] = salts_fp4 % np.uint64(P)
    return out


@dataclass(frozen=True)
class PrivateModelGeometry:
    """All private model architecture, offsets, & tokenizer parameters committed inside `CFG_LEAF_IDX`."""
    n_layers: int
    d_model: int
    d_q: int
    d_kv: int
    head_dim: int
    n_q_heads: int
    n_kv_heads: int
    gqa_ratio: int
    d_ff: int
    s_k_down: int
    tiles_per_layer: int
    q_off: int
    k_off: int
    v_off: int
    o_off: int
    gate_off: int
    up_off: int
    down_off: int
    norm_base: int
    rope_base: int
    embed_base: int
    lm_head_base: int
    v_eff: int
    has_qk_norm: int
    eos_id: int
    tool_end_id: int
    e_emb_biased: int
    e_lm_biased: int
    max_rope_pos: int
    inv_sqrt_dh_q14: int = 1448
    priv_max_cot: int = 256
    think_end_id: int = 151668
    native_ckpt_digest_fp2: tuple[int, int] = (0, 0)


def encode_cfg_leaf_words(
    menv: ModelEnvelope,
    geom: PrivateModelGeometry,
    sys_tokens: list[int],
    cfg_salt_fp4: np.ndarray,
    k_prf_fp4: np.ndarray | None = None,
) -> np.ndarray:
    max_sys = menv.sys_blocks * P2M.WORDS_PER_PERM
    if len(sys_tokens) > max_sys:
        raise ValueError("sys_tokens exceeds envelope sys_blocks capacity")
    out = np.zeros(menv.n_cfg_blocks * P2M.WORDS_PER_PERM, dtype=np.uint64)
    # Block 0: primary dimensions
    b0 = [
        geom.n_layers, geom.d_model, geom.d_q, geom.d_kv,
        geom.head_dim, geom.n_q_heads, geom.n_kv_heads, geom.gqa_ratio,
    ]
    # Block 1: FFN & per-layer tile offsets
    b1 = [
        geom.d_ff, geom.tiles_per_layer, geom.q_off, geom.k_off,
        geom.v_off, geom.o_off, geom.gate_off, geom.up_off,
    ]
    # Block 2: down_proj & tree section bases
    b2 = [
        geom.down_off, geom.s_k_down, geom.norm_base, geom.rope_base,
        geom.embed_base, geom.lm_head_base, geom.v_eff, geom.has_qk_norm,
    ]
    # Block 3: private stop IDs, prompt count, vocab scales, & attention 1/sqrt(head_dim) Q14
    b3 = [
        geom.eos_id, geom.tool_end_id, len(sys_tokens), geom.e_emb_biased,
        geom.e_lm_biased, geom.max_rope_pos, menv.cfg_leaf_idx, geom.inv_sqrt_dh_q14,
    ]
    for blk_i, vals in enumerate((b0, b1, b2, b3)):
        for j, v in enumerate(vals):
            out[blk_i * 8 + j] = np.uint64(int(v) % P)
    # Block 4: 256-bit hiding salt + `priv_max_cot` (`36`) + `think_end_id` (`37`) + native ckpt digest (`38..39`)
    out[32:36] = np.asarray(cfg_salt_fp4, dtype=np.uint64).reshape(4) % np.uint64(P)
    out[36] = np.uint64(int(geom.priv_max_cot) % P)
    out[37] = np.uint64(int(geom.think_end_id) % P)
    out[38] = np.uint64(int(geom.native_ckpt_digest_fp2[0]) % P)
    out[39] = np.uint64(int(geom.native_ckpt_digest_fp2[1]) % P)
    # Blocks 5..: hidden system prompt tokens as (tok + 1)
    for i, tk in enumerate(sys_tokens):
        out[40 + i] = np.uint64((int(tk) + 1) % P)
    return out


# =====================================================================================================================
# The ONE model commitment (`MoEModelCommitment`) + zero-dependency safetensors reader.
#
# `MoEModelCommitment` commits every family in ONE salted Poseidon2 tree (`model_id = root`), uniformly for dense AND
# sparse checkpoints (a dense MLP is the always-on shared slot of an `is_moe = 0` layer):
#   * per layer `l` (tile region at the private `l_base`):
#       - attention projections (`q/k/v/o`, or the MLA low-rank tiles `q_a/q_b/kv_a_with_mqa/kv_b/o`), native order
#         except the standard `q/k` rotary-pair permutation already used by the dense commitment;
#       - `MOE_ROUTER_TILES = E_PAD / t_o` router tiles holding `W_router` (`E x d_model`, rows `e >= E` zero-padded to
#         `E_PAD = 128`) with ONE canonical exponent per layer and the optional router logit bias (gpt-oss) folded into
#         column `d_model` (`x_aug[d_model] = 1`);
#       - one router-correction-bias tile (`e_score_correction_bias`, DeepSeek-V3 / GLM sigmoid routing; zero otherwise);
#       - 100% of ALL `E` routed experts `e = 0 .. E-1` (`gate` rows, `up` rows, `down` rows x ALL K-chunks), with the
#         optional per-expert biases (gpt-oss) folded into column `in_dim` of the last K-chunk;
#       - the always-on shared expert(s) (DeepSeek / GLM), or the dense MLP of a dense layer (`is_moe = 0`).
#   * `DOM_VEC` leaves: EVERY 1-D tensor (all RMSNorm / QK-norm / MLA `*_a_layernorm` gains, attention biases,
#     per-head attention sinks, final norm), chunked by `k_tile`;
#   * full-vocabulary `embed_tokens` / `lm_head` rows and RoPE tables (same encodings as the dense commitment);
#   * private per-layer descriptor leaves (`DOM_MOE_LAYER`, at the envelope-fixed `cfg_leaf_idx - max_layers + l`)
#     holding the private MoE architecture (`is_moe, E, top_k, routing / normalisation / activation kinds, offsets`)
#     and a private `DOM_MOE_CFG` leaf at `cfg_leaf_idx` (0 architecture leakage in public inputs).
# Native formats: `bf16`, native `FP8 E4M3` with `weight_scale_inv` 128x128 block scales (Qwen3-MoE-FP8 / DeepSeek
# FP8), and OCP `MXFP4 E2M1` blocks + `UE8M0` 32-element scales (gpt-oss).  Every native scalar (weights, block scales,
# MXFP4 bytes, biases, sinks) is consumed EXACTLY once (`verify_leaf_manifest_against_safetensors` reconciles 100%).
# =====================================================================================================================

DOM_VEC = 7
DOM_MOE_CFG = 8
DOM_MOE_LAYER = 9

OP_ROUTER = 7
OP_RBIAS = 8
OP_EGATE = 9
OP_EUP = 10
OP_EDOWN = 11
OP_SGATE = 12
OP_SUP = 13
OP_SDOWN = 14
OP_Q_A = 15
OP_Q_B = 16
OP_KV_A = 17
OP_KV_B = 18

FORMAT_MXFP4_E2M1 = 2
FORMAT_RMS_GAMMA = 3         # derived RMSNorm-ready copy of an MLA `*_a_layernorm` gain (`quantize_rmsnorm_gamma`)

MOE_E_PAD = 128
MOE_TOPK_MAX = 8
MOE_SHARED_SLOT = 8          # IO-trace slot index of the shared / dense expert (routed slots are 0..7)
ROUTE_SOFTMAX = 0
ROUTE_SIGMOID = 1
NORM_TOPK = 0                # renormalise over the selected top-k
NORM_ALL = 1                 # normalise over ALL valid experts (softmax without top-k renorm, DeepSeek-V2)
NORM_NONE = 2                # no normalisation (sigmoid without renorm; dense layers)
ACT_SWIGLU = 0
ACT_GPTOSS = 1               # gpt-oss clamped GLU: (clamp(up,-7,7) + 1) * g * sigmoid(1.702 g), g = min(gate, 7)
RSF_ONE_Q14 = 1 << 14

VK_INPUT_LN = 1
VK_POST_LN = 2
VK_Q_NORM = 3
VK_K_NORM = 4
VK_FINAL_NORM = 5
VK_Q_BIAS = 6
VK_K_BIAS = 7
VK_V_BIAS = 8
VK_O_BIAS = 9
VK_SINKS = 10
VK_Q_A_LN = 11
VK_KV_A_LN = 12

MOE_LAYER_FIELDS = (
    "leaf_idx", "layer", "l_base", "is_moe", "n_experts", "top_k", "route_fn", "norm_set",
    "rsf_q14", "act_kind", "use_cbias", "has_bias", "router_off", "rbias_off", "eoff", "tpe",
    "nff_e", "sk_e", "d_ffe", "soff", "nff_s", "sk_s", "d_ffs", "has_shared",
    # ---- per-layer attention metadata (unified Dense / MoE / Sinks / MLA `LLM_INFERENCE_V2`) ----
    "attn_base", "attn_kind", "q_off", "k_off", "v_off", "o_off", "kv_a_off", "kv_b_off",
    "q_a_off", "q_b_off", "attn_win", "has_sink", "sinks_vec_idx", "in_norm_leaf", "post_norm_leaf", "has_o_bias",
)
MOE_LAYER_FIELD_POS = {nm: (i // 8, i % 8) for i, nm in enumerate(MOE_LAYER_FIELDS)}
MOE_N_LAYER_BLOCKS = 6       # 5 field blocks + 1 salt block

# Unified private cfg leaf (`DOM_MOE_CFG`): blocks `0 .. n_cfg_blocks - 1` are BYTE-FOR-BYTE the dense
# `encode_cfg_leaf_words` ABI (geometry, private `eos_id` / `tool_end_id` / `think_end_id` / `priv_max_cot`,
# salt, native digest, hidden `sys_tokens`), followed by `MOE_CFG_EXT_BLOCKS` extension blocks:
MOE_CFG_FIELDS = (
    "leaf_idx", "n_layers", "d_model", "v_eff", "max_layers", "lmeta_base", "e_pad", "embed_base",
    "lm_head_base", "rope_base", "vec_base", "max_rope_pos", "rope_dim", "eos_id", "e_emb_biased", "e_lm_biased",
    "n_q_heads", "n_kv_heads", "head_dim", "attn_kind", "kv_lora_rank", "q_lora_rank", "v_head_dim", "n_vec_leaves",
    "norm_base", "ffn_base", "attn_tpl", "qk_nope_head_dim", "qk_rope_head_dim", "final_norm_vec_idx",
    "has_qk_norm", "inv_sqrt_dh_q14",
)
MOE_CFG_EXT_BLOCKS = 4
MOE_CFG_FIELD_POS = {nm: (i // 8, i % 8) for i, nm in enumerate(MOE_CFG_FIELDS)}   # relative to the ext blocks


def moe_n_cfg_blocks(menv: "ModelEnvelope") -> int:
    return menv.n_cfg_blocks + MOE_CFG_EXT_BLOCKS


def moe_cfg_field_pos(menv: "ModelEnvelope", name: str) -> tuple[int, int]:
    blk, lane = MOE_CFG_FIELD_POS[name]
    return menv.n_cfg_blocks + blk, lane


# ---------------------------------------------------------------------------------------------------------------------
# Zero-dependency (numpy-only) safetensors reader / writer and exact native decoders
# ---------------------------------------------------------------------------------------------------------------------
_ST_DTYPES = {
    "BF16": (2, "torch.bfloat16"), "F16": (2, "torch.float16"), "F32": (4, "torch.float32"),
    "F64": (8, "torch.float64"), "F8_E4M3": (1, "torch.float8_e4m3fn"), "U8": (1, "torch.uint8"),
    "I8": (1, "torch.int8"), "I32": (4, "torch.int32"), "I64": (8, "torch.int64"), "BOOL": (1, "torch.bool"),
}


def _fp8_e4m3_table() -> np.ndarray:
    tbl = np.zeros(256, dtype=np.float64)
    for b in range(256):
        s = -1.0 if (b >> 7) else 1.0
        e = (b >> 3) & 0xF
        m = b & 0x7
        if e == 15 and m == 7:
            tbl[b] = np.nan
        elif e == 0:
            tbl[b] = s * (m / 8.0) * 2.0 ** -6
        else:
            tbl[b] = s * (1.0 + m / 8.0) * 2.0 ** (e - 7)
    return tbl


FP8_E4M3_TABLE = _fp8_e4m3_table()
_FP8_POS_CODES = np.array([b for b in range(127)], dtype=np.uint8)        # 0x00..0x7E (0x7F is NaN)
_FP8_POS_VALS = FP8_E4M3_TABLE[:127]


def decode_fp8_e4m3(raw_u8: np.ndarray) -> np.ndarray:
    v = FP8_E4M3_TABLE[np.asarray(raw_u8, dtype=np.uint8)]
    if np.isnan(v).any():
        raise ValueError("FP8 E4M3 NaN code (0x7F / 0xFF) in checkpoint tensor")
    return v


def encode_fp8_e4m3(vals: np.ndarray) -> np.ndarray:
    """Round-to-nearest (ties to even code) saturating float -> E4M3FN bytes (for synthetic checkpoints)."""
    v = np.asarray(vals, dtype=np.float64)
    a = np.minimum(np.abs(v), 448.0)
    hi = np.clip(np.searchsorted(_FP8_POS_VALS, a), 1, 126)
    lo = hi - 1
    d_lo = a - _FP8_POS_VALS[lo]
    d_hi = _FP8_POS_VALS[hi] - a
    pick_hi = (d_hi < d_lo) | ((d_hi == d_lo) & ((hi & 1) == 0))
    code = np.where(pick_hi, hi, lo).astype(np.uint8)
    code = np.where(a == 0.0, 0, code).astype(np.uint8)
    return np.where(v < 0, code | np.uint8(0x80), code).astype(np.uint8)


def decode_bf16(raw_u16: np.ndarray) -> np.ndarray:
    return (np.asarray(raw_u16, dtype=np.uint16).astype(np.uint32) << np.uint32(16)).view(np.float32).astype(np.float64)


def encode_bf16(vals: np.ndarray) -> np.ndarray:
    """float -> bf16 bit patterns (round-to-nearest-even), for synthetic checkpoints."""
    f = np.asarray(vals, dtype=np.float32).view(np.uint32).astype(np.uint64)
    r = ((f >> np.uint64(16)) & np.uint64(1)) + np.uint64(0x7FFF)
    return ((f + r) >> np.uint64(16)).astype(np.uint16)


def encode_mxfp4(vals: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """float (R, C) with C % 32 == 0 -> OCP MXFP4 (`blocks` (R, C/32, 16) uint8 low-nibble-first, `scales` (R, C/32)
    uint8 UE8M0), nearest E2M1 per element under the smallest block exponent keeping |v| <= 6 * 2^(e-127)."""
    from .mxfp4_commit import E2M1_SIGNED_X2
    v = np.asarray(vals, dtype=np.float64)
    R, C = v.shape
    vb = v.reshape(R, C // 32, 32)
    mx = np.max(np.abs(vb), axis=2)
    e = np.where(mx > 0, np.ceil(np.log2(np.maximum(mx, 1e-300) / 6.0)), -127).astype(np.int64)
    e = np.clip(e, -127, 127)
    scales = (e + 127).astype(np.uint8)
    unit = np.ldexp(1.0, e)[:, :, None]                         # value = (x2 / 2) * 2^e
    x2 = vb / unit * 2.0
    cand = np.array(E2M1_SIGNED_X2, dtype=np.float64)          # nibble -> signed doubled magnitude
    nib = np.argmin(np.abs(x2[..., None] - cand[None, None, None, :]), axis=-1).astype(np.uint8)
    nib = nib.reshape(R, C // 32, 16, 2)
    blocks = (nib[..., 0] | (nib[..., 1] << np.uint8(4))).astype(np.uint8)
    return blocks, scales


def dequant_mxfp4(blocks: np.ndarray, scales: np.ndarray) -> np.ndarray:
    from .mxfp4_commit import dequant_values
    b = np.asarray(blocks, dtype=np.uint8)
    return dequant_values(b.reshape(b.shape[0], -1), np.asarray(scales, dtype=np.uint8))


class SafetensorsDir:
    """Numpy-only reader for a HuggingFace checkpoint directory (`model.safetensors` or sharded index)."""

    def __init__(self, model_dir: str | Path):
        self.dir = Path(model_dir)
        idx_file = self.dir / "model.safetensors.index.json"
        single = self.dir / "model.safetensors"
        if idx_file.exists() and single.exists():
            raise ValueError(f"ambiguous checkpoint dir {self.dir}: both model.safetensors and index.json")
        if idx_file.exists():
            wmap = json.loads(idx_file.read_text())["weight_map"]
        else:
            wmap = {k: "model.safetensors" for k in self._header(single)}
        self.wmap = dict(wmap)
        self._hdr: dict[str, dict] = {}
        for fn in sorted(set(self.wmap.values())):
            for k, meta in self._header(self.dir / fn).items():
                if self.wmap.get(k) != fn:
                    raise ValueError(f"tensor {k} in {fn} not mapped to that shard by the index")
                self._hdr[k] = meta
        if set(self._hdr) != set(self.wmap):
            raise ValueError("index weight_map does not match shard headers")

    @staticmethod
    def _header(path: Path) -> dict:
        with open(path, "rb") as fh:
            n = struct.unpack("<Q", fh.read(8))[0]
            hdr = json.loads(fh.read(n))
        base = 8 + n
        out = {}
        for k, m in hdr.items():
            if k == "__metadata__":
                continue
            if m["dtype"] not in _ST_DTYPES:
                raise ValueError(f"unsupported safetensors dtype {m['dtype']} for {k}")
            s, e = m["data_offsets"]
            out[k] = {"dtype": m["dtype"], "shape": tuple(int(d) for d in m["shape"]), "off": base + s, "len": e - s,
                      "file": path}
        return out

    def names(self) -> list[str]:
        return sorted(self._hdr)

    def __contains__(self, name: str) -> bool:
        return name in self._hdr

    def dtype(self, name: str) -> str:
        return self._hdr[name]["dtype"]

    def shape(self, name: str) -> tuple:
        return self._hdr[name]["shape"]

    def raw(self, name: str) -> bytes:
        m = self._hdr[name]
        with open(m["file"], "rb") as fh:
            fh.seek(m["off"])
            b = fh.read(m["len"])
        nel = int(np.prod(m["shape"])) if m["shape"] else 1
        if len(b) != nel * _ST_DTYPES[m["dtype"]][0]:
            raise ValueError(f"tensor {name}: byte length mismatch")
        return b

    def u8(self, name: str) -> np.ndarray:
        return np.frombuffer(self.raw(name), dtype=np.uint8).reshape(self.shape(name))

    def f64(self, name: str) -> np.ndarray:
        dt = self.dtype(name)
        b = self.raw(name)
        sh = self.shape(name)
        if dt == "BF16":
            return decode_bf16(np.frombuffer(b, dtype="<u2")).reshape(sh)
        if dt == "F16":
            return np.frombuffer(b, dtype="<f2").astype(np.float64).reshape(sh)
        if dt == "F32":
            return np.frombuffer(b, dtype="<f4").astype(np.float64).reshape(sh)
        if dt == "F64":
            return np.frombuffer(b, dtype="<f8").astype(np.float64).reshape(sh)
        if dt == "F8_E4M3":
            return decode_fp8_e4m3(np.frombuffer(b, dtype=np.uint8)).reshape(sh)
        raise ValueError(f"tensor {name}: dtype {dt} has no float decoding")


def write_safetensors(path: str | Path, tensors: dict[str, tuple[str, np.ndarray]]) -> None:
    """Write `{name: (dtype, array_of_raw_storage)}` (bf16 / fp8 passed as their uint16 / uint8 bit patterns)."""
    hdr = {}
    blobs = []
    off = 0
    for k in sorted(tensors):
        dt, arr = tensors[k]
        a = np.ascontiguousarray(arr)
        b = a.tobytes()
        hdr[k] = {"dtype": dt, "shape": list(a.shape), "data_offsets": [off, off + len(b)]}
        blobs.append(b)
        off += len(b)
    hb = json.dumps(hdr, separators=(",", ":")).encode("utf-8")
    hb += b" " * ((8 - len(hb) % 8) % 8)
    with open(path, "wb") as fh:
        fh.write(struct.pack("<Q", len(hb)))
        fh.write(hb)
        for b in blobs:
            fh.write(b)


def compute_safetensors_native_digest_fp2_numpy(model_dir: str | Path) -> tuple[int, int]:
    """128-bit BLAKE2b digest (`(Fp, Fp)`) of ALL raw native tensor bytes in sorted key order (torch dtype strings,
    shape framing, raw little-endian storage bytes), requiring neither torch nor safetensors."""
    st = SafetensorsDir(model_dir)
    h = hashlib.blake2b(digest_size=32, person=b"FPN3-NATCKPT-v1\x00")
    for key in st.names():
        kb = key.encode("utf-8")
        db = _ST_DTYPES[st.dtype(key)][1].encode("ascii")
        sh = st.shape(key)
        h.update(struct.pack("<IIB", len(kb), len(db), len(sh)) + kb + db)
        for dim_v in sh:
            h.update(struct.pack("<Q", dim_v))
        h.update(st.raw(key))
    dig = h.digest()
    return (int.from_bytes(dig[0:8], "little") % P, int.from_bytes(dig[8:16], "little") % P)


# ---------------------------------------------------------------------------------------------------------------------
# Leaf encoders
# ---------------------------------------------------------------------------------------------------------------------
def encode_moe_w_tile_words_batch(menv, tiles_i16, leaf_indices, op_kinds, layer_indices, row_slices, k_chunks,
                                  ew_biased, format_codes, s_k_chunks, expert_ids, salts_fp4) -> np.ndarray:
    """`encode_w_tile_words_batch` + the routed-expert index in meta word `n_dw + 12` (expert 0 for attention /
    shared / dense tiles)."""
    out = encode_w_tile_words_batch(menv, tiles_i16, leaf_indices, op_kinds, layer_indices, row_slices, k_chunks,
                                    ew_biased, format_codes, s_k_chunks, salts_fp4)
    n_dw = menv.n_w_data_blocks * P2M.WORDS_PER_PERM
    out[:, n_dw + 12] = np.asarray(expert_ids, dtype=np.uint64) % np.uint64(P)
    return out


def encode_vec_leaf_words_batch(menv, vals_i16, leaf_indices, vkinds, layers, subs, chunks, e_biased, fmt_codes,
                                n_chunks, salts_fp4) -> np.ndarray:
    N = vals_i16.shape[0]
    n_vw = menv.n_vec_data_blocks * P2M.WORDS_PER_PERM
    out = np.zeros((N, (menv.n_vec_data_blocks + 2) * P2M.WORDS_PER_PERM), dtype=np.uint64)
    out[:, :n_vw] = pack4_i15_2d(vals_i16.reshape(N, menv.k_tile))
    for j, arr in enumerate((leaf_indices, vkinds, layers, subs, chunks, e_biased, fmt_codes, n_chunks)):
        out[:, n_vw + j] = np.asarray(arr, dtype=np.int64).astype(np.uint64) % np.uint64(P)
    out[:, n_vw + 8:n_vw + 12] = salts_fp4 % np.uint64(P)
    return out


def encode_moe_fields_leaf_words(fields: tuple, vals: dict, salt_fp4: np.ndarray, n_blocks: int,
                                 extra_tail: tuple = ()) -> np.ndarray:
    out = np.zeros(n_blocks * P2M.WORDS_PER_PERM, dtype=np.uint64)
    for i, nm in enumerate(fields):
        out[i] = np.uint64(int(vals[nm]) % P)
    t0 = (n_blocks - 1) * P2M.WORDS_PER_PERM
    out[t0:t0 + 4] = np.asarray(salt_fp4, dtype=np.uint64).reshape(4) % np.uint64(P)
    for j, v in enumerate(extra_tail):
        out[t0 + 4 + j] = np.uint64(int(v) % P)
    return out


def encode_moe_layer_leaf_words(meta: dict, salt_fp4: np.ndarray) -> np.ndarray:
    return encode_moe_fields_leaf_words(MOE_LAYER_FIELDS, meta, salt_fp4, MOE_N_LAYER_BLOCKS)


def encode_moe_cfg_leaf_words(menv: "ModelEnvelope", geom: "PrivateModelGeometry", sys_tokens: list[int],
                              cfg: dict, salt_fp4: np.ndarray) -> np.ndarray:
    """Dense-ABI cfg words (`n_cfg_blocks` blocks, incl. salt, native digest & hidden `sys_tokens`) ++ MoE ext."""
    dense = encode_cfg_leaf_words(menv, geom, sys_tokens, salt_fp4)
    ext = np.zeros(MOE_CFG_EXT_BLOCKS * P2M.WORDS_PER_PERM, dtype=np.uint64)
    for i, nm in enumerate(MOE_CFG_FIELDS):
        ext[i] = np.uint64(int(cfg[nm]) % P)
    return np.concatenate([dense, ext])


# ---------------------------------------------------------------------------------------------------------------------
# Logical checkpoint view (family adapters with exact scalar coverage accounting)
# ---------------------------------------------------------------------------------------------------------------------
class _Coverage:
    def __init__(self, st: SafetensorsDir):
        self.st = st
        self.shapes = {k: (st.shape(k) or (1,)) for k in st.names()}
        self.sizes = {k: int(np.prod(sh)) for k, sh in self.shapes.items()}
        self.full_counts = {k: 0 for k in self.shapes}
        self.maps: dict[str, np.ndarray] = {}

    @property
    def n_tensors(self) -> int:
        return len(self.shapes)

    def mark(self, name: str, idx=Ellipsis):
        if idx is Ellipsis and name not in self.maps:
            self.full_counts[name] += 1
            return
        if name not in self.maps:
            self.maps[name] = np.full(self.shapes[name], self.full_counts[name], dtype=np.uint8)
        self.maps[name][idx] += 1

    def report(self) -> dict:
        gaps = []
        for k in self.shapes:
            if k in self.maps:
                if not bool(np.all(self.maps[k] == 1)):
                    gaps.append(k)
            elif self.full_counts[k] != 1:
                gaps.append(k)
        tot = int(sum(self.sizes.values()))
        return {"gaps": gaps, "total": tot}


@dataclass
class _Mat:
    op: int
    W: np.ndarray            # (out, in) float64 (dequantised exactly from the native format)
    fmt: int
    bias: np.ndarray | None = None


def _read_dense_matrix(st: SafetensorsDir, cov: _Coverage, name: str, blk=(128, 128)) -> tuple[np.ndarray, int]:
    """bf16/f16/f32 matrix, or native FP8 E4M3 with `<name>_scale_inv` block scales (`weight_block_size` blocks)."""
    sname = name + "_scale_inv"
    if st.dtype(name) == "F8_E4M3":
        W8 = st.f64(name)
        cov.mark(name)
        if sname not in st:
            raise ValueError(f"FP8 tensor {name} has no {sname}")
        S = st.f64(sname)
        cov.mark(sname)
        bo, bi = int(blk[0]), int(blk[1])
        if S.shape != (-(-W8.shape[0] // bo), -(-W8.shape[1] // bi)):
            raise ValueError(f"{sname}: shape {S.shape} inconsistent with weight_block_size {blk} for {W8.shape}")
        Sx = np.repeat(np.repeat(S, bo, axis=0), bi, axis=1)[:W8.shape[0], :W8.shape[1]]
        return W8 * Sx, FORMAT_FP8_E4M3
    cov.mark(name)
    return st.f64(name), FORMAT_BF16_R32


def _cfg_get(cfg: dict, *keys, default=None):
    for k in keys:
        if k in cfg and cfg[k] is not None:
            return cfg[k]
    return default


def _stream_moe_logical_model(model_dir: str | Path):
    """Stream a dense / Qwen3-MoE(-FP8) / gpt-oss (MXFP4) / DeepSeek-GLM (shared experts + MLA) checkpoint one
    layer at a time so 20B–30B+ checkpoints peak at <1 GiB transient float64 memory instead of materializing all
    layers simultaneously, while marking every consumed native scalar in `_Coverage`."""
    mdir = Path(model_dir)
    cfg = json.loads((mdir / "config.json").read_text())
    st = SafetensorsDir(mdir)
    cov = _Coverage(st)
    fp8_blk = tuple((cfg.get("quantization_config") or {}).get("weight_block_size") or (128, 128))

    def _rdm(name):
        return _read_dense_matrix(st, cov, name, fp8_blk)
    nL = int(cfg["num_hidden_layers"])
    d_model = int(cfg["hidden_size"])
    n_q = int(cfg["num_attention_heads"])
    n_kv = int(_cfg_get(cfg, "num_key_value_heads", default=n_q))
    head_dim = int(_cfg_get(cfg, "head_dim", default=d_model // n_q))
    mt = str(cfg.get("model_type", ""))
    n_group = int(_cfg_get(cfg, "n_group", default=1) or 1)
    topk_group = int(_cfg_get(cfg, "topk_group", default=n_group) or n_group)
    if n_group > 1 and topk_group < n_group:
        raise NotImplementedError("group-limited top-k routing (n_group > topk_group) is not supported")
    top_k_cfg = int(_cfg_get(cfg, "num_experts_per_tok", "experts_per_token", "moe_topk", default=0) or 0)
    scoring = str(_cfg_get(cfg, "scoring_func", default="softmax"))
    rsf = float(_cfg_get(cfg, "routed_scaling_factor", default=1.0))
    if mt == "gpt_oss":
        norm_topk = True
    else:
        norm_topk = bool(_cfg_get(cfg, "norm_topk_prob", default=(mt == "qwen3_moe")))

    sw = int(_cfg_get(cfg, "sliding_window", default=0) or 0)
    ltypes = cfg.get("layer_types")
    attn_kind = 1 if "model.layers.0.self_attn.kv_a_proj_with_mqa.weight" in st else 0
    qk_nope = int(_cfg_get(cfg, "qk_nope_head_dim", default=0) or 0)
    qk_rope = int(_cfg_get(cfg, "qk_rope_head_dim", default=head_dim) or head_dim)
    v_head = int(_cfg_get(cfg, "v_head_dim", default=head_dim) or head_dim)
    if attn_kind == 1:
        # MLA as (decompressed) MHA: one K/V head per query head, qk head dim = nope + rope, V / o_proj zero-padded
        # from `v_head_dim` to the qk head dim (pure layout: the native scalars are consumed exactly once).
        head_dim = qk_nope + qk_rope
        n_kv = n_q
        if v_head > head_dim:
            raise NotImplementedError("MLA v_head_dim > qk_nope_head_dim + qk_rope_head_dim is not supported")

    def _attn_win(li: int) -> int:
        if isinstance(ltypes, list) and li < len(ltypes):
            return sw if str(ltypes[li]).startswith("sliding") else 0
        if sw and mt == "mistral":
            return sw
        if sw and bool(cfg.get("use_sliding_window", False)):
            # Qwen2 semantics: SWA only on layers `li >= max_window_layers`
            return sw if li >= int(cfg.get("max_window_layers", 0) or 0) else 0
        return 0

    def _read_layer(li: int) -> dict:
        p = f"model.layers.{li}"
        L = {"attn": [], "vecs": [], "attn_win": _attn_win(li)}
        # ----- attention -----
        if f"{p}.self_attn.q_proj.weight" in st:
            W, f = _rdm(f"{p}.self_attn.q_proj.weight")
            if f"{p}.self_attn.kv_a_proj_with_mqa.weight" not in st:
                W = to_rotary_pairs(W.reshape(n_q, head_dim, -1).swapaxes(1, 2), head_dim).swapaxes(1, 2).reshape(W.shape)
            L["attn"].append(_Mat(OP_Q, W, f))
        if f"{p}.self_attn.q_a_proj.weight" in st:
            for nm, op in (("q_a_proj", OP_Q_A), ("q_b_proj", OP_Q_B)):
                W, f = _rdm(f"{p}.self_attn.{nm}.weight")
                L["attn"].append(_Mat(op, W, f))
        if f"{p}.self_attn.k_proj.weight" in st:
            W, f = _rdm(f"{p}.self_attn.k_proj.weight")
            W = to_rotary_pairs(W.reshape(n_kv, head_dim, -1).swapaxes(1, 2), head_dim).swapaxes(1, 2).reshape(W.shape)
            L["attn"].append(_Mat(OP_K, W, f))
            W, f = _rdm(f"{p}.self_attn.v_proj.weight")
            L["attn"].append(_Mat(OP_V, W, f))
        if f"{p}.self_attn.kv_a_proj_with_mqa.weight" in st:
            for nm, op in (("kv_a_proj_with_mqa", OP_KV_A), ("kv_b_proj", OP_KV_B)):
                W, f = _rdm(f"{p}.self_attn.{nm}.weight")
                L["attn"].append(_Mat(op, W, f))
        W, f = _rdm(f"{p}.self_attn.o_proj.weight")
        if attn_kind == 1 and v_head != head_dim:
            Wp = np.zeros((W.shape[0], n_q * head_dim), dtype=np.float64)
            for h in range(n_q):
                Wp[:, h * head_dim:h * head_dim + v_head] = W[:, h * v_head:(h + 1) * v_head]
            W = Wp
        L["attn"].append(_Mat(OP_O, W, f))
        for nm, vk in (("input_layernorm", VK_INPUT_LN), ("post_attention_layernorm", VK_POST_LN),
                       ("self_attn.q_norm", VK_Q_NORM), ("self_attn.k_norm", VK_K_NORM),
                       ("self_attn.q_a_layernorm", VK_Q_A_LN), ("self_attn.kv_a_layernorm", VK_KV_A_LN),
                       ("self_attn.q_proj.bias", VK_Q_BIAS), ("self_attn.k_proj.bias", VK_K_BIAS),
                       ("self_attn.v_proj.bias", VK_V_BIAS), ("self_attn.o_proj.bias", VK_O_BIAS),
                       ("self_attn.sinks", VK_SINKS)):
            tn = f"{p}.{nm}" if nm.endswith(".bias") or nm.endswith("sinks") else f"{p}.{nm}.weight"
            if tn in st:
                v = st.f64(tn).reshape(-1)
                cov.mark(tn)
                if vk in (VK_Q_NORM, VK_K_NORM):
                    v = to_rotary_pairs(v, head_dim)
                L["vecs"].append((vk, 0, v, FORMAT_BF16_R32))
        # ----- MLP / MoE -----
        rname = f"{p}.mlp.gate.weight" if f"{p}.mlp.gate.weight" in st else f"{p}.mlp.router.weight"
        L["experts"] = []
        L["shared"] = None
        if rname in st:
            Wr, _ = _rdm(rname)
            E = int(Wr.shape[0])
            br = None
            if f"{p}.mlp.router.bias" in st:
                br = st.f64(f"{p}.mlp.router.bias").reshape(-1)
                cov.mark(f"{p}.mlp.router.bias")
            cb = None
            if f"{p}.mlp.gate.e_score_correction_bias" in st:
                cb = st.f64(f"{p}.mlp.gate.e_score_correction_bias").reshape(-1)
                cov.mark(f"{p}.mlp.gate.e_score_correction_bias")
            L.update(is_moe=1, E=E, top_k=top_k_cfg, router_W=Wr, router_b=br, cbias=cb,
                     route_fn=ROUTE_SIGMOID if scoring == "sigmoid" else ROUTE_SOFTMAX,
                     norm_set=(NORM_TOPK if norm_topk else (NORM_ALL if scoring != "sigmoid" else NORM_NONE)),
                     rsf=rsf, act_kind=ACT_GPTOSS if mt == "gpt_oss" else ACT_SWIGLU)
            gu_b = f"{p}.mlp.experts.gate_up_proj_blocks"
            if gu_b in st:      # gpt-oss fused MXFP4 experts (gate/up rows interleaved)
                blk = st.u8(gu_b)
                scl = st.u8(f"{p}.mlp.experts.gate_up_proj_scales")
                cov.mark(gu_b)
                cov.mark(f"{p}.mlp.experts.gate_up_proj_scales")
                gub = st.f64(f"{p}.mlp.experts.gate_up_proj_bias")
                cov.mark(f"{p}.mlp.experts.gate_up_proj_bias")
                dblk = st.u8(f"{p}.mlp.experts.down_proj_blocks")
                dscl = st.u8(f"{p}.mlp.experts.down_proj_scales")
                cov.mark(f"{p}.mlp.experts.down_proj_blocks")
                cov.mark(f"{p}.mlp.experts.down_proj_scales")
                db = st.f64(f"{p}.mlp.experts.down_proj_bias")
                cov.mark(f"{p}.mlp.experts.down_proj_bias")
                def _dq_exp(e: int):
                    GU = dequant_mxfp4(blk[e], scl[e])
                    D = dequant_mxfp4(dblk[e], dscl[e])
                    return {
                        "gate": _Mat(OP_EGATE, GU[0::2], FORMAT_MXFP4_E2M1, gub[e, 0::2]),
                        "up": _Mat(OP_EUP, GU[1::2], FORMAT_MXFP4_E2M1, gub[e, 1::2]),
                        "down": _Mat(OP_EDOWN, D[:, :GU.shape[0] // 2], FORMAT_MXFP4_E2M1, db[e]),
                    }
                if E >= 8:
                    from concurrent.futures import ThreadPoolExecutor
                    with ThreadPoolExecutor(max_workers=min(8, E)) as _ex_pool:
                        L["experts"].extend(_ex_pool.map(_dq_exp, range(E)))
                else:
                    for e in range(E):
                        L["experts"].append(_dq_exp(e))
            else:
                for e in range(E):
                    ex = {}
                    for nm, op in (("gate_proj", OP_EGATE), ("up_proj", OP_EUP), ("down_proj", OP_EDOWN)):
                        W, f = _rdm(f"{p}.mlp.experts.{e}.{nm}.weight")
                        ex[nm.split("_")[0]] = _Mat(op, W, f)
                    L["experts"].append(ex)
            for sp in ("shared_experts", "shared_expert"):
                if f"{p}.mlp.{sp}.gate_proj.weight" in st:
                    sh = {}
                    for nm, op in (("gate_proj", OP_SGATE), ("up_proj", OP_SUP), ("down_proj", OP_SDOWN)):
                        W, f = _rdm(f"{p}.mlp.{sp}.{nm}.weight")
                        sh[nm.split("_")[0]] = _Mat(op, W, f)
                    L["shared"] = sh
        else:
            sh = {}
            for nm, op in (("gate_proj", OP_SGATE), ("up_proj", OP_SUP), ("down_proj", OP_SDOWN)):
                W, f = _rdm(f"{p}.mlp.{nm}.weight")
                sh[nm.split("_")[0]] = _Mat(op, W, f)
            L.update(is_moe=0, E=0, top_k=0, router_W=None, router_b=None, cbias=None, route_fn=ROUTE_SOFTMAX,
                     norm_set=NORM_NONE, rsf=1.0, act_kind=ACT_SWIGLU, shared=sh)
        return L

    def _read_tail() -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        emb = st.f64("model.embed_tokens.weight")
        cov.mark("model.embed_tokens.weight")
        if "lm_head.weight" in st:
            lm = st.f64("lm_head.weight")
            cov.mark("lm_head.weight")
        else:
            lm = emb
        fin = st.f64("model.norm.weight").reshape(-1)
        cov.mark("model.norm.weight")
        return emb, lm, fin

    eos_raw = cfg.get("eos_token_id", 0)
    meta = {
        "cfg": cfg, "n_layers": nL, "d_model": d_model, "n_q_heads": n_q, "n_kv_heads": n_kv, "head_dim": head_dim,
        "rope_theta": float(cfg.get("rope_theta", 10000.0)),
        "rope_dim": qk_rope,
        "rope_offset": qk_nope if attn_kind == 1 else 0,
        "attn_kind": attn_kind,
        "kv_lora_rank": int(_cfg_get(cfg, "kv_lora_rank", default=0) or 0),
        "q_lora_rank": int(_cfg_get(cfg, "q_lora_rank", default=0) or 0),
        "v_head_dim": v_head,
        "qk_nope_head_dim": qk_nope,
        "eos_id": int(eos_raw[0]) if isinstance(eos_raw, list) else int(eos_raw),
    }
    return meta, _read_layer, _read_tail, cov


def load_moe_logical_model(model_dir: str | Path) -> tuple[dict, _Coverage]:
    """Parse a dense / Qwen3-MoE(-FP8) / gpt-oss (MXFP4) / DeepSeek-GLM (shared experts + MLA) checkpoint into a
    family-agnostic logical model, marking every consumed native scalar exactly once."""
    meta, read_layer, read_tail, cov = _stream_moe_logical_model(model_dir)
    layers = [read_layer(li) for li in range(meta["n_layers"])]
    emb, lm, fin = read_tail()
    model = dict(meta, layers=layers, embed=emb, lm_head=lm, final_norm=fin)
    return model, cov


def _tile_matrix(menv: ModelEnvelope, W: np.ndarray, bias: np.ndarray | None):
    """(out, in) [+ bias folded into column `in`] -> canonical tiles `(n_rs * sk, t_o, k_w)`, ew_biased, n_rs, sk.
    For `sk == 1`, `k_w == in_eff <= k_tile` (zero tail omitted losslessly until padded by `_TrimmedTileStore`)."""
    out_d, in_d = W.shape
    in_eff = in_d + (1 if bias is not None else 0)
    n_rs = -(-out_d // menv.t_o)
    sk = -(-in_eff // menv.k_tile)
    k_w = in_eff if sk == 1 else sk * menv.k_tile
    Wp = np.zeros((n_rs * menv.t_o, k_w), dtype=np.float64)
    Wp[:out_d, :in_d] = W
    if bias is not None:
        Wp[:out_d, in_d] = np.asarray(bias, dtype=np.float64).reshape(-1)
    if sk == 1:
        t = Wp.reshape(n_rs, menv.t_o, k_w)
    else:
        t = Wp.reshape(n_rs, menv.t_o, sk, menv.k_tile).transpose(0, 2, 1, 3).reshape(n_rs * sk, menv.t_o, menv.k_tile)
    q, ew = canonical_dyadic_quantize_batch_tiles(t)
    return q, ew + SCALE_EXP_BIAS, n_rs, sk


def _dequant_tiles_to_matrix(tiles: np.ndarray, ewb: np.ndarray, n_rs: int, sk: int, menv: ModelEnvelope) -> np.ndarray:
    sc = np.ldexp(1.0, -(np.asarray(ewb, dtype=np.int64) - SCALE_EXP_BIAS))[:, None, None]
    t = tiles.astype(np.float64) * sc
    return t.reshape(n_rs, sk, menv.t_o, menv.k_tile).transpose(0, 2, 1, 3).reshape(n_rs * menv.t_o, sk * menv.k_tile)


class _TrimmedTileStore:
    """Lossless zero-tail-trimmed `(n_tiles, t_o, k_tile)` `int16` tile store for 20B–30B+ MoE commitments.

    Every committed tile `(t_o, k_tile)` has identically zero entries beyond its layer/matrix input width
    (`e.g. 768` or `2048` inside `k_tile = 4096`). Storing each contiguous run trimmed to its rightmost
    non-zero column cuts `Qwen3-30B-A3B-FP8` (`2.75M` tiles across `6,144` experts) from `180.4 GiB` to
    `~55 GiB` RAM with zero approximation and exact `(..., t_o, k_tile)` `int16` reconstruction on slice/index."""

    def __init__(self, runs: list[tuple[int, int, np.ndarray]], n_tiles: int, t_o: int, k_tile: int):
        import bisect
        self._starts = [r[0] for r in runs]
        self._ends = [r[1] for r in runs]
        self._slabs = [r[2] for r in runs]
        self._bisect = bisect.bisect_right
        self.shape = (int(n_tiles), int(t_o), int(k_tile))
        self.dtype = np.dtype(np.int16)

    def __len__(self) -> int:
        return self.shape[0]

    def __getitem__(self, idx):
        n_tot, t_o, kt = self.shape
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < 0:
                i += n_tot
            if i < 0 or i >= n_tot:
                raise IndexError(i)
            r = self._bisect(self._starts, i) - 1
            out = np.zeros((t_o, kt), dtype=np.int16)
            sl = self._slabs[r][i - self._starts[r]]
            if sl.shape[-1]:
                out[:, :sl.shape[-1]] = sl
            return out
        if isinstance(idx, slice):
            s0, s1, step = idx.indices(n_tot)
            if step != 1:
                return np.stack([self[i] for i in range(s0, s1, step)], axis=0) if s1 > s0 else np.zeros((0, t_o, kt), dtype=np.int16)
            m = max(0, s1 - s0)
            out = np.zeros((m, t_o, kt), dtype=np.int16)
            if m == 0:
                return out
            r = max(0, self._bisect(self._starts, s0) - 1)
            while r < len(self._starts) and self._starts[r] < s1:
                a = max(s0, self._starts[r])
                b = min(s1, self._ends[r])
                if b > a:
                    sl = self._slabs[r][a - self._starts[r]:b - self._starts[r]]
                    if sl.shape[-1]:
                        out[a - s0:b - s0, :, :sl.shape[-1]] = sl
                r += 1
            return out
        arr_i = np.asarray(idx, dtype=np.int64)
        return np.stack([self[int(i)] for i in arr_i], axis=0)


def _tile_residency_budget() -> tuple[int, int]:
    """`(resident_cap_bytes, lazy_lru_bytes)`: committed int16 weight tiles stay resident in host RAM up to 1/8 of the
    `ResourceBudget` host-RAM limit (cgroup-aware); a streamed store keeps a decoded-layer LRU of the same size."""
    from .budget import ResourceBudget
    cap = int(ResourceBudget.for_device(0).host_ram_limit_bytes // 8)
    return cap, cap


class _LazyLayerTileStore:
    """Bounded-RAM (2-layer LRU) on-demand `(n_tiles, t_o, k_tile)` `int16` tile store backed by safetensors.

    Streams 20B–30B+ MoE checkpoints (`gpt-oss-20b`, `Qwen3-30B-A3B-FP8`, `DeepSeek-V2-Lite-Chat`) with `~4–5 GiB`
    total RAM instead of keeping 40–60+ GiB of dequantized tiles resident, while exposing the EXACT same
    `__getitem__` interface and bit-identical `int16` tiles as `_TrimmedTileStore`."""

    def __init__(self, model_dir: Path, menv: ModelEnvelope, n_tiles: int, tpl_a: int,
                 ffn_ranges: list[tuple[int, int]], *, max_cached_layers: int = 2):
        import bisect
        self._dir = Path(model_dir)
        self._menv = menv
        self._tpl_a = int(tpl_a)
        self._nL = len(ffn_ranges)
        self._na = self._nL * self._tpl_a
        self._ffn_starts = [r[0] for r in ffn_ranges]
        self._ffn_ends = [r[1] for r in ffn_ranges]
        self._bisect = bisect.bisect_right
        self._max_cached = max(1, int(max_cached_layers))
        self._meta = None
        self._read_layer = None
        self._cache: dict[int, tuple[_TrimmedTileStore, _TrimmedTileStore]] = {}
        self.shape = (int(n_tiles), int(menv.t_o), int(menv.k_tile))
        self.dtype = np.dtype(np.int16)

    def __len__(self) -> int:
        return self.shape[0]

    def __getstate__(self):
        # the safetensors reader is a closure and the LRU holds GB-scale decoded layers: both are rebuilt on demand
        st = dict(self.__dict__)
        st.update(_meta=None, _read_layer=None, _cache={})
        return st

    def _ensure_reader(self):
        if self._read_layer is None:
            meta, read_layer, _read_tail, _cov = _stream_moe_logical_model(self._dir)
            self._meta = meta
            self._read_layer = read_layer

    def _load_layer(self, li: int) -> tuple[_TrimmedTileStore, _TrimmedTileStore]:
        hit = self._cache.get(li)
        if hit is not None:
            self._cache[li] = self._cache.pop(li)
            return hit
        self._ensure_reader()
        L = self._read_layer(li)
        ar, _am, _ae, _aeb, _abt, _offs, _ac = MoEModelCommitment._tile_attn_layer(
            self._menv, li, L, self._meta, li * self._tpl_a,
        )
        f0, f1 = self._ffn_starts[li], self._ffn_ends[li]
        fr, _fm, _fe, _lm, _cur = MoEModelCommitment._tile_ffn_layer(
            self._menv, int(self._meta["d_model"]), li, L, f0,
        )
        t_o, kt = self._menv.t_o, self._menv.k_tile
        a_store = _TrimmedTileStore(ar, (li + 1) * self._tpl_a, t_o, kt)
        f_store = _TrimmedTileStore(fr, f1, t_o, kt)
        while len(self._cache) >= self._max_cached:
            self._cache.pop(next(iter(self._cache)))
        self._cache[li] = (a_store, f_store)
        return a_store, f_store

    def _layer_of(self, i: int) -> tuple[int, bool]:
        if i < self._na:
            return i // self._tpl_a, True
        r = self._bisect(self._ffn_starts, i) - 1
        if r < 0 or i >= self._ffn_ends[r]:
            raise IndexError(f"tile index {i} outside committed FFN layer ranges")
        return r, False

    def __getitem__(self, idx):
        n_tot, t_o, kt = self.shape
        if isinstance(idx, (int, np.integer)):
            i = int(idx)
            if i < 0:
                i += n_tot
            if i < 0 or i >= n_tot:
                raise IndexError(i)
            li, is_attn = self._layer_of(i)
            a_st, f_st = self._load_layer(li)
            return a_st[i] if is_attn else f_st[i]
        if isinstance(idx, slice):
            s0, s1, step = idx.indices(n_tot)
            if step != 1:
                return np.stack([self[i] for i in range(s0, s1, step)], axis=0) if s1 > s0 else np.zeros((0, t_o, kt), dtype=np.int16)
            m = max(0, s1 - s0)
            out = np.zeros((m, t_o, kt), dtype=np.int16)
            if m == 0:
                return out
            pos = s0
            while pos < s1:
                li, is_attn = self._layer_of(pos)
                a_st, f_st = self._load_layer(li)
                end_seg = (li + 1) * self._tpl_a if is_attn else self._ffn_ends[li]
                seg_hi = min(s1, end_seg)
                out[pos - s0:seg_hi - s0] = a_st[pos:seg_hi] if is_attn else f_st[pos:seg_hi]
                pos = seg_hi
            return out
        arr_i = np.asarray(idx, dtype=np.int64)
        return np.stack([self[int(i)] for i in arr_i], axis=0)


_ATTN_BIAS_VK = {OP_Q: VK_Q_BIAS, OP_K: VK_K_BIAS, OP_V: VK_V_BIAS, OP_O: VK_O_BIAS}
W_BIAS_EB_LANE = 4           # salt-block lane of the attention-bias exponent (`0` = no bias)
W_BIAS_PACK_LANE0 = 5        # first salt-block lane of `pack4_i15(bias[t_o])`
NORM_WIN_LANE = 7            # norm-leaf metadata lane of the private per-layer sliding window (`0` = full causal)
_W_BIAS_EB_LANE, _W_BIAS_PACK_LANE0, _NORM_WIN_LANE = W_BIAS_EB_LANE, W_BIAS_PACK_LANE0, NORM_WIN_LANE


def open_bias_fields(opens, t_o: int) -> tuple[np.ndarray, np.ndarray]:
    """Return `(eb_biased (N,), bias_tile (N, t_o))` from tile openings (`0` defaults for bias-free tiles)."""
    eb = np.array([int(o.get("eb_biased", 0)) for o in opens], dtype=np.int64)
    bias = np.zeros((len(opens), t_o), dtype=np.int64)
    for i, o in enumerate(opens):
        bt = o.get("bias_tile")
        if bt is not None:
            bias[i] = np.asarray(bt, dtype=np.int64).reshape(t_o)
    return eb, bias


def apply_norm_win_word(menv: ModelEnvelope, words_1d: np.ndarray, attn_win: int) -> np.ndarray:
    """Write the private per-layer window length (`0` = full causal) into norm leaf metadata word `7`."""
    if int(attn_win) == 0:
        return words_1d
    if int(attn_win) < 0 or int(attn_win) >= (1 << 21):
        raise ValueError(f"attn_win={attn_win} outside [0, 2^21)")
    out = np.array(words_1d, dtype=np.uint64, copy=True)
    b0 = menv.n_vec_data_blocks * P2M.WORDS_PER_PERM + menv.n_qk_words
    out[b0 + NORM_WIN_LANE] = np.uint64(int(attn_win))
    return out


def apply_attn_bias_words(menv: ModelEnvelope, words_2d: np.ndarray, eb: np.ndarray, bias: np.ndarray) -> np.ndarray:
    """Attention bias words `(eb_biased, pack4_i15(bias[t_o]))` in the tile salt block (`eb_biased == 0` <=> no bias).
    Bias-carrying tiles are attention tiles (expert id 0)."""
    eb = np.asarray(eb, dtype=np.int64).reshape(-1)
    if not np.any(eb):
        return words_2d
    if (menv.t_o // 4) + _W_BIAS_PACK_LANE0 > P2M.WORDS_PER_PERM:
        raise ValueError(f"attention bias words need t_o <= 12 (got t_o={menv.t_o})")
    bt = np.asarray(bias, dtype=np.int64).reshape(len(eb), menv.t_o)
    out = np.array(words_2d, dtype=np.uint64, copy=True)
    base = menv.n_w_data_blocks * P2M.WORDS_PER_PERM + P2M.WORDS_PER_PERM
    on = eb != 0
    out[on, base + _W_BIAS_EB_LANE] = eb[on].astype(np.uint64) % np.uint64(P)
    for w in range(menv.t_o // 4):
        pk = P2M.pack4_i15(bt[:, 4 * w:4 * w + 4].reshape(-1)).reshape(len(eb))
        out[on, base + _W_BIAS_PACK_LANE0 + w] = pk[on]
    return out


def _dense_norm_from_vecs(menv: ModelEnvelope, vecs: dict, head_dim: int):
    """Dense-ABI quantisation of the input / post RMSNorm + QK-Norm gammas (`quantize_rmsnorm_gamma` rules)."""
    kt = menv.k_tile
    out = {}
    for key, vk in (("in", VK_INPUT_LN), ("post", VK_POST_LN)):
        v = vecs.get(vk)
        if v is None:
            out[key] = (np.zeros(kt, dtype=np.int16), SCALE_EXP_BIAS)
        else:
            g, e = quantize_rmsnorm_gamma(np.asarray(v, dtype=np.float32), kt)
            out[key] = (g, e + SCALE_EXP_BIAS)
    qg = np.zeros(menv.head_dim_max, dtype=np.int16)
    kg = np.zeros(menv.head_dim_max, dtype=np.int16)
    eq_b = ek_b = SCALE_EXP_BIAS
    has_qk = int(VK_Q_NORM in vecs and VK_K_NORM in vecs)
    if has_qk:
        qg_raw = np.asarray(vecs[VK_Q_NORM], dtype=np.float32)       # already rotary-pair ordered
        kg_raw = np.asarray(vecs[VK_K_NORM], dtype=np.float32)
        sqrt_hd = math.sqrt(float(head_dim))
        mx_q = max(float(np.max(np.abs(qg_raw))) * sqrt_hd, 1e-6)
        mx_k = max(float(np.max(np.abs(kg_raw))) * sqrt_hd, 1e-6)
        e_q = max(-16, min(11, int(math.floor(math.log2(float(MAX_QUANT_MAG) / mx_q)))))
        e_k = max(-16, min(11, int(math.floor(math.log2(float(MAX_QUANT_MAG) / mx_k)))))
        qg[:head_dim] = np.clip(np.rint(qg_raw * (sqrt_hd * math.ldexp(1.0, e_q - 3))), -MAX_QUANT_MAG, MAX_QUANT_MAG).astype(np.int16)
        kg[:head_dim] = np.clip(np.rint(kg_raw * (sqrt_hd * math.ldexp(1.0, e_k - 3))), -MAX_QUANT_MAG, MAX_QUANT_MAG).astype(np.int16)
        eq_b, ek_b = e_q + SCALE_EXP_BIAS, e_k + SCALE_EXP_BIAS
    out["qk"] = (qg, kg, eq_b, ek_b, has_qk)
    return out


_EXP_MAT_CACHE_BYTES = 6 << 30          # floor; the effective cap scales with the host-RAM budget


def _exp_mat_cache_bytes() -> int:
    """Dequantised expert-matrix LRU cap: max(6 GiB, 1/6 of the `ResourceBudget` host-RAM limit) -- a 128-expert
    Qwen3-30B layer is ~15 GiB of float64, so a 6 GiB cap re-dequantises experts for every token of a layer."""
    global _EXP_MAT_CAP
    if _EXP_MAT_CAP is None:
        from .budget import ResourceBudget
        _EXP_MAT_CAP = max(_EXP_MAT_CACHE_BYTES, int(ResourceBudget.for_device(0).host_ram_limit_bytes // 6))
    return _EXP_MAT_CAP


_EXP_MAT_CAP: int | None = None


@dataclass
class MoEModelCommitment:
    """100%-coverage salted Poseidon2 commitment of a dense OR sparse-MoE checkpoint (all `E` experts) in the
    UNIFIED layout consumed by the single `LLM_INFERENCE_V2` circuit:

      * `[0, L * attn_tpl)`: attention tiles of every layer in the dense attention ABI
        (`l * attn_tpl + {q,k,v,o}_off + row_slice`, rotary-pair q/k rows, q/k/v/o bias in the tile salt block);
        MLA layers (`attn_kind = 1`) hold `q | q_a, q_b | kv_a, kv_b | o` tiles at their per-layer offsets;
      * `[ffn_base, n_tiles)`: per-layer FFN regions (`l_base`): router (all `E_pad = 128` rows), correction bias,
        EVERY routed expert `e = 0 .. E-1` (gate / up / all down K-chunks) and the shared / dense MLP;
      * `DOM_VEC` vector leaves (norms, biases, sinks, MLA layernorms, final norm, exact native values);
      * `DOM_NORM` dense-ABI norm leaves `norm_base + {2l, 2l+1, 2L}` (+ per-layer sliding window word);
      * `DOM_ROPE`, `DOM_EMB`, `DOM_LM` leaves, `DOM_MOE_LAYER[l]` descriptors and the private `DOM_MOE_CFG` leaf
        (dense cfg ABI incl. hidden `sys_tokens`, private `eos_id` / `tool_end_id` / `think_end_id` + MoE ext)."""
    menv: ModelEnvelope
    max_layers: int
    cfg_vals: dict
    cfg_salt_fp4: np.ndarray
    native_digest_fp2: tuple[int, int]
    layer_meta: list[dict]
    layer_salts: np.ndarray
    n_tiles: int
    tiles_i16: np.ndarray
    tile_meta: np.ndarray            # (n_tiles, 7) int64: op, layer, row_slice, k_chunk, ew_biased, fmt, s_k
    tile_expert: np.ndarray          # (n_tiles,) int64
    tile_salts: np.ndarray
    tile_bias_eb: np.ndarray         # (n_tiles,) int64 (attention tiles only; 0 = no bias)
    tile_bias_i16: np.ndarray        # (n_tiles, t_o) int16
    vec_i16: np.ndarray              # (n_vec, k_tile)
    vec_meta: np.ndarray             # (n_vec, 6) int64: vkind, layer, sub, chunk, e_biased, n_chunks
    vec_fmt: np.ndarray
    vec_salts: np.ndarray
    norm_gamma_main: np.ndarray      # (2L + 1, k_tile) int16 (dense ABI)
    norm_ex_biased: np.ndarray
    norm_q_gamma: np.ndarray
    norm_k_gamma: np.ndarray
    norm_eq_biased: np.ndarray
    norm_ek_biased: np.ndarray
    norm_attn_win: np.ndarray
    norm_salts: np.ndarray
    embed_i16: np.ndarray
    embed_salts: np.ndarray
    lm_head_i16: np.ndarray
    lm_salts: np.ndarray
    rope_cos_q13: np.ndarray
    rope_sin_q13: np.ndarray
    rope_salts: np.ndarray
    sys_tokens: list
    geom: PrivateModelGeometry
    tree: P2M.Poseidon2Tree
    vec_rms_idx: dict = field(default_factory=dict)   # (VK_*_A_LN, layer) -> absolute RMSNorm-ready vec leaf index

    @property
    def model_id(self) -> tuple[int, int, int, int]:
        return tuple(int(x) for x in self.tree.root)

    @property
    def model_id_bytes(self) -> bytes:
        return b"".join(int(x).to_bytes(8, "little") for x in self.model_id)

    @property
    def lmeta_base(self) -> int:
        return self.menv.cfg_leaf_idx - self.max_layers

    # ---------------------------------------------------------------- per-layer tiling
    @staticmethod
    def _emit_runs(menv, runs, metas, experts, cursor, q, ewb, n_rs, sk, op, fmt, li, e=0, k_trim=None):
        kt = menv.k_tile
        q_i16 = np.asarray(q, dtype=np.int16)
        n_cur = n_rs * sk
        if k_trim is None:
            nz = np.flatnonzero(np.any(q_i16 != 0, axis=(0, 1)))
            k_tr = int(nz[-1]) + 1 if len(nz) else 0
        else:
            k_tr = min(kt, int(k_trim), int(q_i16.shape[2]))
        runs.append((cursor, cursor + n_cur, np.ascontiguousarray(q_i16[:, :, :k_tr])))
        for i in range(n_cur):
            metas.append((op, li, i // sk, i % sk, int(ewb[i]), fmt, sk))
            experts.append(e)
        return cursor + n_cur

    @classmethod
    def _tile_attn_layer(cls, menv: ModelEnvelope, li: int, L: dict, model: dict, a_base: int):
        t_o = menv.t_o
        runs, metas, experts, ebs, bts = [], [], [], [], []
        offs = {}
        cursor = a_base
        vecs = {vk: v for vk, _sub, v, _f in L["vecs"]}
        hd = int(model["head_dim"])
        for m in L["attn"]:
            q, ewb, n_rs, sk = _tile_matrix(menv, m.W, None)
            offs[m.op] = cursor - a_base
            eb = np.zeros(n_rs * sk, dtype=np.int64)
            bt = np.zeros((n_rs * sk, t_o), dtype=np.int16)
            vk = _ATTN_BIAS_VK.get(m.op)
            if int(model["attn_kind"]) == 0 and vk is not None and vk in vecs:
                if sk != 1:
                    raise ValueError("attention bias requires a single K-chunk")
                b = np.asarray(vecs[vk], dtype=np.float64).reshape(-1)
                if m.op in (OP_Q, OP_K):
                    b = to_rotary_pairs(b.reshape(-1, hd), hd).reshape(-1)
                bp = np.zeros(n_rs * t_o, dtype=np.float64)
                bp[:len(b)] = b
                qb, e_b = canonical_dyadic_quantize_2d(bp[None, :])
                if np.any(qb):
                    bt[:] = qb.reshape(n_rs, t_o)
                    eb[:] = e_b + SCALE_EXP_BIAS
            cursor = cls._emit_runs(menv, runs, metas, experts, cursor, q, ewb, n_rs, sk, m.op, m.fmt, li,
                                    k_trim=m.W.shape[1] if sk == 1 else menv.k_tile)
            ebs.append(eb)
            bts.append(bt)
        return runs, metas, experts, np.concatenate(ebs), np.concatenate(bts), offs, cursor

    @classmethod
    def _tile_ffn_layer(cls, menv: ModelEnvelope, d_model: int, li: int, L: dict, l_base: int):
        kt, t_o = menv.k_tile, menv.t_o
        runs, metas, experts = [], [], []
        cursor = l_base

        def _emit(q, ewb, n_rs, sk, op, fmt, e=0, k_trim=None):
            nonlocal cursor
            cursor = cls._emit_runs(menv, runs, metas, experts, cursor, q, ewb, n_rs, sk, op, fmt, li, e, k_trim)

        router_off = cursor - l_base
        E = int(L["E"])
        if E > MOE_E_PAD:
            raise ValueError(f"E={E} exceeds MOE_E_PAD={MOE_E_PAD}")
        if int(L["top_k"]) > MOE_TOPK_MAX:
            raise ValueError(f"top_k={L['top_k']} exceeds MOE_TOPK_MAX={MOE_TOPK_MAX}")
        has_bias = int(L.get("router_b") is not None or any(x["gate"].bias is not None for x in L["experts"]))
        Rp = np.zeros((MOE_E_PAD, kt), dtype=np.float64)
        if E:
            Rp[:E, :d_model] = L["router_W"]
            if L["router_b"] is not None:
                if d_model >= kt:
                    raise ValueError("router bias needs a free padding column (d_model < k_tile)")
                Rp[:E, d_model] = L["router_b"]
        rq, re = canonical_dyadic_quantize_2d(Rp)
        n_rt = MOE_E_PAD // t_o
        _emit(rq.reshape(n_rt, t_o, kt), np.full(n_rt, re + SCALE_EXP_BIAS), n_rt, 1, OP_ROUTER, FORMAT_BF16_R32,
              k_trim=d_model + (1 if L.get("router_b") is not None else 0))
        rbias_off = cursor - l_base
        cbv = np.zeros(t_o * kt, dtype=np.float64)
        if L.get("cbias") is not None:
            cbv[:E] = L["cbias"]
        cq, ce = canonical_dyadic_quantize_2d(cbv.reshape(1, -1))
        _emit(cq.reshape(1, t_o, kt), np.array([ce + SCALE_EXP_BIAS]), 1, 1, OP_RBIAS, FORMAT_BF16_R32)
        eoff = cursor - l_base
        nff_e = sk_e = d_ffe = tpe = 0
        ex_list = L["experts"]
        def _tile_one_exp(pair):
            e, ex = pair
            d_ffe_ = int(ex["gate"].W.shape[0])
            if d_ffe_ % t_o or ex["down"].W.shape != (d_model, d_ffe_):
                raise ValueError(f"layer {li} expert {e}: bad shapes")
            gq, gew, nff_e_, gsk = _tile_matrix(menv, ex["gate"].W, ex["gate"].bias)
            uq, uew, _, usk = _tile_matrix(menv, ex["up"].W, ex["up"].bias)
            if gsk != 1 or usk != 1:
                raise ValueError("gate/up input (d_model [+ bias]) must fit one k_tile")
            dq, dew, nrs_d, sk_e_ = _tile_matrix(menv, ex["down"].W, ex["down"].bias)
            if sk_e_ > menv.s_k_max:
                raise ValueError(f"expert down K-chunks {sk_e_} > s_k_max {menv.s_k_max}")
            return e, ex, d_ffe_, nff_e_, gq, gew, uq, uew, dq, dew, nrs_d, sk_e_

        if len(ex_list) >= 8:
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=min(8, len(ex_list))) as _tp:
                tiled_ex = list(_tp.map(_tile_one_exp, enumerate(ex_list)))
        else:
            tiled_ex = [_tile_one_exp(pair) for pair in enumerate(ex_list)]
        for e, ex, d_ffe, nff_e, gq, gew, uq, uew, dq, dew, nrs_d, sk_e in tiled_ex:
            e0 = cursor
            _emit(gq, gew, nff_e, 1, OP_EGATE, ex["gate"].fmt, e, k_trim=d_model + (1 if ex["gate"].bias is not None else 0))
            _emit(uq, uew, nff_e, 1, OP_EUP, ex["up"].fmt, e, k_trim=d_model + (1 if ex["up"].bias is not None else 0))
            _emit(dq, dew, nrs_d, sk_e, OP_EDOWN, ex["down"].fmt, e,
                  k_trim=(d_ffe + (1 if ex["down"].bias is not None else 0)) if sk_e == 1 else kt)
            tpe = cursor - e0
        soff = cursor - l_base
        nff_s = sk_s = d_ffs = 0
        sh = L.get("shared")
        if sh is not None:
            d_ffs = int(sh["gate"].W.shape[0])
            if d_ffs % t_o:
                raise ValueError("shared d_ff must be divisible by t_o")
            gq, gew, nff_s, gsk = _tile_matrix(menv, sh["gate"].W, sh["gate"].bias)
            uq, uew, _, usk = _tile_matrix(menv, sh["up"].W, sh["up"].bias)
            if gsk != 1 or usk != 1:
                raise ValueError("shared gate/up input must fit one k_tile")
            _emit(gq, gew, nff_s, 1, OP_SGATE, sh["gate"].fmt, k_trim=d_model + (1 if sh["gate"].bias is not None else 0))
            _emit(uq, uew, nff_s, 1, OP_SUP, sh["up"].fmt, k_trim=d_model + (1 if sh["up"].bias is not None else 0))
            dq, dew, _, sk_s = _tile_matrix(menv, sh["down"].W, sh["down"].bias)
            if sk_s > menv.s_k_max:
                raise ValueError(f"shared down K-chunks {sk_s} > s_k_max {menv.s_k_max}")
            _emit(dq, dew, d_model // t_o, sk_s, OP_SDOWN, sh["down"].fmt,
                  k_trim=(d_ffs + (1 if sh["down"].bias is not None else 0)) if sk_s == 1 else kt)
        lmeta = {
            "layer": li, "l_base": l_base, "is_moe": int(L["is_moe"]), "n_experts": E, "top_k": int(L["top_k"]),
            "route_fn": int(L["route_fn"]), "norm_set": int(L["norm_set"]),
            "rsf_q14": int(round(float(L["rsf"]) * RSF_ONE_Q14)), "act_kind": int(L["act_kind"]),
            "use_cbias": int(L.get("cbias") is not None), "has_bias": has_bias,
            "router_off": router_off, "rbias_off": rbias_off, "eoff": eoff, "tpe": tpe,
            "nff_e": nff_e, "sk_e": sk_e, "d_ffe": d_ffe, "soff": soff, "nff_s": nff_s, "sk_s": sk_s,
            "d_ffs": d_ffs, "has_shared": int(sh is not None),
        }
        return runs, metas, experts, lmeta, cursor

    @staticmethod
    def _coalesce(runs, max_slab_bytes: int = 256 << 20):
        """Merge adjacent equal-width runs up to `max_slab_bytes`, releasing input refs incrementally to avoid 2x RAM."""
        coal, grp, grp_bytes = [], [], 0
        for idx in range(len(runs)):
            r = runs[idx]
            runs[idx] = None
            r_bytes = int(r[2].nbytes)
            if grp and (grp[-1][2].shape[-1] != r[2].shape[-1] or grp[-1][1] != r[0]
                        or grp_bytes + r_bytes > max_slab_bytes):
                coal.append(grp[0] if len(grp) == 1 else (grp[0][0], grp[-1][1], np.concatenate([x[2] for x in grp], axis=0)))
                grp, grp_bytes = [], 0
            grp.append(r)
            grp_bytes += r_bytes
        if grp:
            coal.append(grp[0] if len(grp) == 1 else (grp[0][0], grp[-1][1], np.concatenate([x[2] for x in grp], axis=0)))
        return coal

    # ---------------------------------------------------------------- build
    @classmethod
    def build_from_logical(cls, model: dict, menv: ModelEnvelope, *, max_layers: int = 64, max_rope_pos: int = 16,
                           native_digest_fp2=(0, 0), salts: dict | None = None, sys_tokens: list[int] | None = None,
                           tool_end_id: int | None = None, think_end_id: int | None = None, priv_max_cot: int = 256,
                           B=None, _ref: "MoEModelCommitment | None" = None,
                           _force_lazy_tiles: bool = False) -> "MoEModelCommitment":
        """Lay out & hash 100% of a logical model.  `salts` (from an existing commitment) makes the build
        deterministic for reconciliation; otherwise fresh OS-CSPRNG salts are drawn.  `_ref` (reconciliation):
        every re-derived per-layer tile slab is verified element-by-element (or leaf-hash-by-leaf-hash in streaming
        lazy mode) against `_ref` instead of stored."""
        kt, t_o = menv.k_tile, menv.t_o
        d_model = int(model["d_model"])
        nL = int(model["n_layers"])
        hd = int(model["head_dim"])
        if nL > max_layers:
            raise ValueError(f"n_layers={nL} exceeds max_layers={max_layers}")
        if d_model > kt or d_model % t_o:
            raise ValueError(f"d_model={d_model} must be <= k_tile and divisible by t_o")
        layers = iter(model["layers"])
        first = next(layers)

        def _all_layers():
            yield first
            yield from layers

        sl = salts or {}
        stream_dir = model.get("_stream_model_dir")
        tpl_a = None
        attn_runs, attn_metas, attn_exp, attn_eb, attn_bt = [], [], [], [], []
        ffn_runs, ffn_metas, ffn_exp = [], [], []
        attn_salts_l, ffn_salts_l, ffn_ranges = [], [], []
        layer_meta, vecs, norms, offs0 = [], [], [], None
        cursor = None
        use_lazy = False
        lazy_layers = 2
        prehashed_leaves: np.ndarray | None = None

        def _hash_layer_runs(runs_, metas_, exps_, eb_, bt_, l_salts_):
            if not runs_:
                return
            i0, i1 = runs_[0][0], runs_[-1][1]
            lt_store = _TrimmedTileStore(runs_, i1, t_o, kt)
            tm_arr = np.array(metas_, dtype=np.int64).reshape(-1, 7)
            ex_arr = np.array(exps_, dtype=np.int64)
            from concurrent.futures import ThreadPoolExecutor

            def _enc_slice(ab):
                c0, c1 = ab
                rel0, rel1 = c0 - i0, c1 - i0
                w = encode_moe_w_tile_words_batch(
                    menv, lt_store[c0:c1], np.arange(c0, c1, dtype=np.int64),
                    tm_arr[rel0:rel1, 0], tm_arr[rel0:rel1, 1], tm_arr[rel0:rel1, 2],
                    tm_arr[rel0:rel1, 3], tm_arr[rel0:rel1, 4], tm_arr[rel0:rel1, 5],
                    tm_arr[rel0:rel1, 6], ex_arr[rel0:rel1], l_salts_[rel0:rel1],
                )
                if eb_ is not None:
                    w = apply_attn_bias_words(menv, w, eb_[rel0:rel1], bt_[rel0:rel1])
                return w

            with ThreadPoolExecutor(max_workers=8) as _ep:
                for c0 in range(i0, i1, 8192):
                    c1 = min(i1, c0 + 8192)
                    if c1 - c0 >= 2048:
                        step = (c1 - c0 + 7) // 8
                        slices = [(j, min(c1, j + step)) for j in range(c0, c1, step)]
                        wblk = np.concatenate(list(_ep.map(_enc_slice, slices)), axis=0)
                    else:
                        wblk = _enc_slice((c0, c1))
                    prehashed_leaves[c0:c1] = P2M.sponge_hash_batch(wblk, domain=DOM_W_TILE, B=B)

        for li, L in enumerate(_all_layers()):
            if tpl_a is None:
                tpl_a = sum(int(-(-m.W.shape[0] // t_o)) * int(-(-m.W.shape[1] // kt)) for m in L["attn"])
                cursor = nL * tpl_a
            ar, am, ae, aeb, abt, offs, ac = cls._tile_attn_layer(menv, li, L, model, li * tpl_a)
            if ac - li * tpl_a != tpl_a:
                raise ValueError(f"layer {li}: non-uniform attention tile count")
            if offs0 is None:
                offs0 = offs
            elif offs != offs0:
                raise ValueError(f"layer {li}: non-uniform attention layout")
            f0_li = cursor
            fr, fm, fe, lmeta, cursor = cls._tile_ffn_layer(menv, d_model, li, L, cursor)
            ffn_ranges.append((f0_li, cursor))
            if li == 0 and stream_dir is not None:
                l0_bytes = sum(int(r[2].nbytes) for r in ar) + sum(int(r[2].nbytes) for r in fr)
                # Resident vs streamed weight tiles: a host-RAM budget decision (`ResourceBudget`), never a fixed
                # constant.  Streamed tiles are re-derived from the shards on every spot-check access, so a model whose
                # tiles fit the budget (Qwen3-4B: ~7 GiB) stays resident; 20B-30B MoE checkpoints stream with a
                # budget-sized layer LRU.  The commitment (leaves, salts, `model_id`) is identical either way.
                resident_cap, lru_cap = _tile_residency_budget()
                use_lazy = bool(_force_lazy_tiles or (l0_bytes * nL > resident_cap)
                                or (_ref is not None and isinstance(_ref.tiles_i16, _LazyLayerTileStore)))
                lazy_layers = max(2, int(lru_cap // max(1, l0_bytes)))
                if use_lazy:
                    prehashed_leaves = np.zeros((1 << menv.weight_tree_depth, 4), dtype=np.uint64)

            if use_lazy:
                if "tile" in sl:
                    a_salts = sl["tile"][li * tpl_a:(li + 1) * tpl_a]
                    f_salts = sl["tile"][f0_li:cursor]
                else:
                    a_salts = random_salt_fp4(len(am))
                    f_salts = random_salt_fp4(len(fm))
                attn_salts_l.append(a_salts)
                ffn_salts_l.append(f_salts)
                _hash_layer_runs(ar, am, ae, aeb, abt, a_salts)
                _hash_layer_runs(fr, fm, fe, None, None, f_salts)
                if _ref is not None:
                    for i0_, i1_, metas_, exps_ in (
                        (li * tpl_a, (li + 1) * tpl_a, am, ae),
                        (f0_li, cursor, fm, fe),
                    ):
                        if i1_ <= i0_:
                            continue
                        if not np.array_equal(prehashed_leaves[i0_:i1_], _ref.tree.levels[0][i0_:i1_]):
                            raise ValueError(f"committed tile leaf hash mismatch at layer {li} [{i0_}, {i1_})")
                        if not np.array_equal(np.array(metas_, dtype=np.int64), _ref.tile_meta[i0_:i1_]):
                            raise ValueError(f"committed tile_meta mismatch at layer {li}")
                        if not np.array_equal(np.array(exps_, dtype=np.int64), _ref.tile_expert[i0_:i1_]):
                            raise ValueError(f"committed tile_expert mismatch at layer {li}")
                ar, fr = [], []
            elif _ref is not None:
                for runs_, metas_, exps_ in ((ar, am, ae), (fr, fm, fe)):
                    if not runs_:
                        continue
                    i0, i1 = runs_[0][0], runs_[-1][1]
                    lt_store = _TrimmedTileStore(runs_, i1, t_o, kt)
                    for c0 in range(i0, i1, 4096):
                        c1 = min(i1, c0 + 4096)
                        if not np.array_equal(lt_store[c0:c1], _ref.tiles_i16[c0:c1]):
                            raise ValueError(f"committed tiles_i16 mismatch at layer {li} [{c0}, {c1})")
                    if not np.array_equal(np.array(metas_, dtype=np.int64), _ref.tile_meta[i0:i1]):
                        raise ValueError(f"committed tile_meta mismatch at layer {li}")
                    if not np.array_equal(np.array(exps_, dtype=np.int64), _ref.tile_expert[i0:i1]):
                        raise ValueError(f"committed tile_expert mismatch at layer {li}")
                ar, fr = [], []
            attn_runs.extend(ar)
            attn_metas.extend(am)
            attn_exp.extend(ae)
            attn_eb.append(aeb)
            attn_bt.append(abt)
            ffn_runs.extend(fr)
            ffn_metas.extend(fm)
            ffn_exp.extend(fe)
            lvec = {vk: v for vk, _s, v, _f in L["vecs"]}
            norms.append(_dense_norm_from_vecs(menv, lvec, hd))
            lmeta.update({
                "attn_base": li * tpl_a, "attn_kind": int(model["attn_kind"]),
                "q_off": offs.get(OP_Q, 0), "k_off": offs.get(OP_K, 0), "v_off": offs.get(OP_V, 0),
                "o_off": offs.get(OP_O, 0), "kv_a_off": offs.get(OP_KV_A, 0), "kv_b_off": offs.get(OP_KV_B, 0),
                "q_a_off": offs.get(OP_Q_A, 0), "q_b_off": offs.get(OP_Q_B, 0), "attn_win": int(L.get("attn_win", 0)),
                "has_sink": int(VK_SINKS in lvec), "sinks_vec_idx": 0, "in_norm_leaf": 0, "post_norm_leaf": 0,
                "has_o_bias": int(VK_O_BIAS in lvec),
            })
            layer_meta.append(lmeta)
            vecs.extend((vk, li, sub, v, fmt) for vk, sub, v, fmt in L["vecs"])
            # MLA latent RMSNorm gains: a derived `sub = 1` leaf in the exact `quantize_rmsnorm_gamma` encoding of the
            # dense-ABI norm leaves (`x_int = (h / rms) * gamma * 2^{e_x}`), consumed by the in-circuit latent RMSNorm.
            for vk in (VK_Q_A_LN, VK_KV_A_LN):
                if vk in lvec:
                    if len(lvec[vk]) > kt:
                        raise ValueError("MLA latent rank exceeds k_tile")
                    vecs.append((vk, li, 1, lvec[vk], FORMAT_RMS_GAMMA))
            if use_lazy or (li & 3) == 3:
                try:
                    import ctypes
                    ctypes.CDLL("libc.so.6").malloc_trim(0)
                except Exception:
                    pass
        n_tiles = cursor
        tile_meta = np.array(attn_metas + ffn_metas, dtype=np.int64).reshape(-1, 7)
        tile_expert = np.array(attn_exp + ffn_exp, dtype=np.int64)
        if _ref is not None:
            if n_tiles != _ref.n_tiles:
                raise ValueError(f"total tiles mismatch: {n_tiles} != {_ref.n_tiles}")
            tiles_i16 = _ref.tiles_i16
        elif use_lazy:
            tiles_i16 = _LazyLayerTileStore(stream_dir, menv, n_tiles, tpl_a, ffn_ranges, max_cached_layers=lazy_layers)
        else:
            tstore = _TrimmedTileStore(cls._coalesce(attn_runs + ffn_runs), n_tiles, t_o, kt)
            tiles_i16 = tstore[:] if (n_tiles * t_o * kt * 2 <= (4 << 30)) else tstore
        del attn_runs, ffn_runs
        tile_bias_eb = np.zeros(n_tiles, dtype=np.int64)
        tile_bias_i16 = np.zeros((n_tiles, t_o), dtype=np.int16)
        na = nL * tpl_a
        tile_bias_eb[:na] = np.concatenate(attn_eb)
        tile_bias_i16[:na] = np.concatenate(attn_bt)

        tail_fn = model.get("_read_tail")
        if tail_fn is not None:
            emb_f64, lm_f64, fin_f64 = tail_fn()
        else:
            emb_f64 = np.asarray(model["embed"], dtype=np.float64)
            lm_f64 = np.asarray(model["lm_head"], dtype=np.float64)
            fin_f64 = model["final_norm"]

        vecs.append((VK_FINAL_NORM, nL, 0, fin_f64, FORMAT_BF16_R32))
        vec_rows, vec_meta, vec_fmt, vec_first = [], [], [], {}
        vec_rms = {}
        for vk, li, sub, v, fmt in vecs:
            nch = -(-len(v) // kt)
            if fmt == FORMAT_RMS_GAMMA:
                vec_rms[(vk, li)] = len(vec_rows)
                q, e = quantize_rmsnorm_gamma(np.asarray(v, dtype=np.float32), kt)
                vec_rows.append(q.reshape(-1))
                vec_meta.append((vk, li, sub, 0, e + SCALE_EXP_BIAS, 1))
                vec_fmt.append(fmt)
                continue
            vec_first.setdefault((vk, li), len(vec_rows))
            for c in range(nch):
                seg = np.zeros(kt, dtype=np.float64)
                part = v[c * kt:(c + 1) * kt]
                seg[:len(part)] = part
                q, e = canonical_dyadic_quantize_2d(seg.reshape(1, -1))
                vec_rows.append(q.reshape(-1))
                vec_meta.append((vk, li, sub, c, e + SCALE_EXP_BIAS, nch))
                vec_fmt.append(fmt)
        vec_i16 = np.stack(vec_rows).astype(np.int16)
        vec_meta_a = np.array(vec_meta, dtype=np.int64)
        n_vec = len(vec_rows)

        # dense-ABI norm leaves (input LN + QK-Norm + window | post LN | final norm)
        n_norm = 2 * nL + 1
        ng = np.zeros((n_norm, kt), dtype=np.int16)
        nex = np.zeros(n_norm, dtype=np.int64)
        nqg = np.zeros((n_norm, menv.head_dim_max), dtype=np.int16)
        nkg = np.zeros((n_norm, menv.head_dim_max), dtype=np.int16)
        neq = np.full(n_norm, SCALE_EXP_BIAS, dtype=np.int64)
        nek = np.full(n_norm, SCALE_EXP_BIAS, dtype=np.int64)
        nwin = np.zeros(n_norm, dtype=np.int64)
        has_qk = int(norms[0]["qk"][4]) if norms else 0
        for li, nm in enumerate(norms):
            ng[2 * li], nex[2 * li] = nm["in"]
            ng[2 * li + 1], nex[2 * li + 1] = nm["post"]
            nqg[2 * li], nkg[2 * li], neq[2 * li], nek[2 * li], hq = nm["qk"]
            if int(hq) != has_qk:
                raise ValueError("non-uniform QK-Norm across layers")
            nwin[2 * li] = int(layer_meta[li]["attn_win"])
        gfin, exfin = quantize_rmsnorm_gamma(np.asarray(fin_f64, dtype=np.float32), kt)
        ng[2 * nL], nex[2 * nL] = gfin, exfin + SCALE_EXP_BIAS

        emb_i16, e_emb = canonical_dyadic_quantize_2d(emb_f64)
        del emb_f64
        lm_i16, e_lm = canonical_dyadic_quantize_2d(lm_f64)
        del lm_f64
        if _ref is not None:
            for nm_, a, b in (("vec_i16", vec_i16, _ref.vec_i16), ("vec_meta", vec_meta_a, _ref.vec_meta),
                              ("vec_fmt", np.array(vec_fmt, dtype=np.int64), _ref.vec_fmt),
                              ("embed_i16", emb_i16, _ref.embed_i16), ("lm_head_i16", lm_i16, _ref.lm_head_i16),
                              ("norm_gamma_main", ng, _ref.norm_gamma_main), ("tile_bias_i16", tile_bias_i16, _ref.tile_bias_i16)):
                if a.shape != b.shape or not np.array_equal(a, b):
                    raise ValueError(f"committed array {nm_} does not match the safetensors re-derivation")
        v_eff = int(emb_i16.shape[0])
        rope_dim = int(model["rope_dim"])
        if rope_dim > menv.head_dim_max:
            raise ValueError("rope_dim exceeds head_dim_max")
        rope_cfg = model.get("cfg")
        rcos, rsin = build_rope_tables(max_rope_pos, menv.head_dim_max, rope_dim, float(model["rope_theta"]), rope_cfg,
                                       rope_offset=int(model.get("rope_offset", 0) or 0))
        _inv, _msc, sm_mult = rope_frequencies(rope_cfg, rope_dim, float(model["rope_theta"]))

        vec_base = n_tiles
        norm_base = vec_base + n_vec
        rope_base = norm_base + n_norm
        embed_base = rope_base + max_rope_pos
        lm_head_base = embed_base + v_eff
        total_used = lm_head_base + v_eff
        lmeta_base = menv.cfg_leaf_idx - max_layers
        if total_used > lmeta_base:
            raise ValueError(f"total leaves {total_used} exceed capacity {lmeta_base}; increase weight_tree_depth")

        if use_lazy:
            tile_salts = np.concatenate(attn_salts_l + ffn_salts_l, axis=0)
        else:
            tile_salts = sl.get("tile", random_salt_fp4(n_tiles))
        vec_salts = sl.get("vec", random_salt_fp4(n_vec))
        norm_salts = sl.get("norm", random_salt_fp4(n_norm))
        emb_salts = sl.get("emb", random_salt_fp4(v_eff))
        lm_salts = sl.get("lm", random_salt_fp4(v_eff))
        rope_salts = sl.get("rope", random_salt_fp4(max_rope_pos))
        layer_salts = sl.get("layer", random_salt_fp4(nL))
        cfg_salt = sl.get("cfg", random_salt_fp4(1)[0])

        attn_kind = int(model["attn_kind"])
        n_q, n_kv = int(model["n_q_heads"]), int(model["n_kv_heads"])
        qk_rope = int(model["rope_dim"])
        qk_nope = int(model.get("qk_nope_head_dim", 0) or 0)
        hd_eff = (qk_nope + qk_rope) if attn_kind == 1 else hd
        if hd_eff != hd:
            raise ValueError("MLA logical head_dim must equal qk_nope_head_dim + qk_rope_head_dim")
        isqrt = int(round(16384.0 * sm_mult / math.sqrt(float(hd_eff))))
        eos_id = int(model["eos_id"])
        tool_id = int(v_eff - 1 if tool_end_id is None else tool_end_id)
        think_id = int(v_eff - 2 if think_end_id is None else think_end_id)
        sys_toks = [int(t) for t in (sys_tokens or [])]
        geom = PrivateModelGeometry(
            n_layers=nL, d_model=d_model, d_q=n_q * hd, d_kv=n_kv * hd, head_dim=hd, n_q_heads=n_q,
            n_kv_heads=n_kv, gqa_ratio=max(1, n_q // max(1, n_kv)), d_ff=t_o, s_k_down=1, tiles_per_layer=tpl_a,
            q_off=offs0.get(OP_Q, offs0.get(OP_Q_B, 0)), k_off=offs0.get(OP_K, 0), v_off=offs0.get(OP_V, 0),
            o_off=offs0.get(OP_O, 0),
            gate_off=0, up_off=0, down_off=0, norm_base=norm_base, rope_base=rope_base, embed_base=embed_base,
            lm_head_base=lm_head_base, v_eff=v_eff, has_qk_norm=has_qk, eos_id=eos_id, tool_end_id=tool_id,
            e_emb_biased=e_emb + SCALE_EXP_BIAS, e_lm_biased=e_lm + SCALE_EXP_BIAS, max_rope_pos=max_rope_pos,
            inv_sqrt_dh_q14=isqrt, priv_max_cot=int(priv_max_cot), think_end_id=think_id,
            native_ckpt_digest_fp2=(int(native_digest_fp2[0]) % P, int(native_digest_fp2[1]) % P),
        )
        cfg_vals = {
            "leaf_idx": menv.cfg_leaf_idx, "n_layers": nL, "d_model": d_model, "v_eff": v_eff,
            "max_layers": max_layers, "lmeta_base": lmeta_base, "e_pad": MOE_E_PAD, "embed_base": embed_base,
            "lm_head_base": lm_head_base, "rope_base": rope_base, "vec_base": vec_base, "max_rope_pos": max_rope_pos,
            "rope_dim": rope_dim, "eos_id": eos_id, "e_emb_biased": e_emb + SCALE_EXP_BIAS,
            "e_lm_biased": e_lm + SCALE_EXP_BIAS, "n_q_heads": n_q, "n_kv_heads": n_kv,
            "head_dim": hd, "attn_kind": attn_kind, "kv_lora_rank": model["kv_lora_rank"],
            "q_lora_rank": model["q_lora_rank"], "v_head_dim": model["v_head_dim"], "n_vec_leaves": n_vec,
            "norm_base": norm_base, "ffn_base": nL * tpl_a, "attn_tpl": tpl_a, "qk_nope_head_dim": qk_nope,
            "qk_rope_head_dim": qk_rope, "final_norm_vec_idx": vec_base + vec_first[(VK_FINAL_NORM, nL)],
            "has_qk_norm": has_qk, "inv_sqrt_dh_q14": isqrt,
        }
        obj_vec_rms = {k: vec_base + v for k, v in vec_rms.items()}
        for li, lm_ in enumerate(layer_meta):
            lm_["leaf_idx"] = lmeta_base + li
            lm_["in_norm_leaf"] = norm_base + 2 * li
            lm_["post_norm_leaf"] = norm_base + 2 * li + 1
            if lm_["has_sink"]:
                lm_["sinks_vec_idx"] = vec_base + vec_first[(VK_SINKS, li)]
        if _ref is not None:
            for li, lm_ in enumerate(layer_meta):
                if lm_ != _ref.layer_meta[li]:
                    raise ValueError(f"private layer descriptor mismatch at layer {li}")

        obj = cls(menv=menv, max_layers=max_layers, cfg_vals=cfg_vals, cfg_salt_fp4=cfg_salt,
                  native_digest_fp2=geom.native_ckpt_digest_fp2, layer_meta=layer_meta, layer_salts=layer_salts,
                  n_tiles=n_tiles, tiles_i16=tiles_i16, tile_meta=tile_meta, tile_expert=tile_expert,
                  tile_salts=tile_salts, tile_bias_eb=tile_bias_eb, tile_bias_i16=tile_bias_i16, vec_i16=vec_i16,
                  vec_meta=vec_meta_a, vec_fmt=np.array(vec_fmt, dtype=np.int64), vec_salts=vec_salts,
                  norm_gamma_main=ng, norm_ex_biased=nex, norm_q_gamma=nqg, norm_k_gamma=nkg, norm_eq_biased=neq,
                  norm_ek_biased=nek, norm_attn_win=nwin, norm_salts=norm_salts,
                  embed_i16=emb_i16, embed_salts=emb_salts, lm_head_i16=lm_i16, lm_salts=lm_salts,
                  rope_cos_q13=rcos, rope_sin_q13=rsin, rope_salts=rope_salts, sys_tokens=sys_toks, geom=geom,
                  tree=None)
        obj.vec_rms_idx = obj_vec_rms
        obj.tree = P2M.Poseidon2Tree.build(
            obj._all_leaves(B=B, prehashed_tile_leaves=prehashed_leaves), depth=menv.weight_tree_depth, B=B,
        )
        return obj

    def _tile_words(self, i0: int, i1: int) -> np.ndarray:
        tm = self.tile_meta[i0:i1]
        w = encode_moe_w_tile_words_batch(
            self.menv, self.tiles_i16[i0:i1], np.arange(i0, i1, dtype=np.int64), tm[:, 0], tm[:, 1], tm[:, 2],
            tm[:, 3], tm[:, 4], tm[:, 5], tm[:, 6], self.tile_expert[i0:i1], self.tile_salts[i0:i1])
        return apply_attn_bias_words(self.menv, w, self.tile_bias_eb[i0:i1], self.tile_bias_i16[i0:i1])

    def norm_leaf_words(self, ni: int) -> np.ndarray:
        nL = self.geom.n_layers
        w = encode_norm_leaf_words(
            self.menv, self.geom.norm_base + ni, ni // 2, 2 if ni == 2 * nL else (ni & 1),
            self.norm_gamma_main[ni], int(self.norm_ex_biased[ni]), self.norm_q_gamma[ni], self.norm_k_gamma[ni],
            self.geom.has_qk_norm if (ni < 2 * nL and (ni & 1) == 0) else 0,
            int(self.norm_eq_biased[ni]), int(self.norm_ek_biased[ni]), self.norm_salts[ni])
        if int(self.norm_attn_win[ni]):
            b0 = self.menv.n_vec_data_blocks * P2M.WORDS_PER_PERM + self.menv.n_qk_words
            w[b0 + _NORM_WIN_LANE] = np.uint64(int(self.norm_attn_win[ni]))
        return w

    def layer_leaf_words(self, li: int) -> np.ndarray:
        return encode_moe_layer_leaf_words(self.layer_meta[li], self.layer_salts[li])

    def cfg_leaf_words(self) -> np.ndarray:
        return encode_moe_cfg_leaf_words(self.menv, self.geom, self.sys_tokens, self.cfg_vals, self.cfg_salt_fp4)

    def vec_leaf_words(self, vi: int) -> np.ndarray:
        vm = self.vec_meta
        vb = self.cfg_vals["vec_base"]
        return encode_vec_leaf_words_batch(self.menv, self.vec_i16[vi:vi + 1], np.array([vb + vi]), vm[vi:vi + 1, 0],
                                           vm[vi:vi + 1, 1], vm[vi:vi + 1, 2], vm[vi:vi + 1, 3], vm[vi:vi + 1, 4],
                                           self.vec_fmt[vi:vi + 1], vm[vi:vi + 1, 5], self.vec_salts[vi:vi + 1])[0]

    def _all_leaves(self, B=None, prehashed_tile_leaves: np.ndarray | None = None) -> np.ndarray:
        menv = self.menv
        c = self.cfg_vals
        if prehashed_tile_leaves is not None:
            leaves = prehashed_tile_leaves
        else:
            leaves = np.zeros((1 << menv.weight_tree_depth, 4), dtype=np.uint64)
            from concurrent.futures import ThreadPoolExecutor
            with ThreadPoolExecutor(max_workers=8) as _enc_pool:
                for i0 in range(0, self.n_tiles, 8192):
                    i1 = min(self.n_tiles, i0 + 8192)
                    if i1 - i0 >= 2048:
                        step = (i1 - i0 + 7) // 8
                        slices = [(j, min(i1, j + step)) for j in range(i0, i1, step)]
                        words_blk = np.concatenate(list(_enc_pool.map(lambda ab: self._tile_words(ab[0], ab[1]), slices)), axis=0)
                    else:
                        words_blk = self._tile_words(i0, i1)
                    leaves[i0:i1] = P2M.sponge_hash_batch(words_blk, domain=DOM_W_TILE, B=B)
        nv = len(self.vec_i16)
        vm = self.vec_meta
        vb = c["vec_base"]
        leaves[vb:vb + nv] = P2M.sponge_hash_batch(encode_vec_leaf_words_batch(
            menv, self.vec_i16, vb + np.arange(nv), vm[:, 0], vm[:, 1], vm[:, 2], vm[:, 3], vm[:, 4], self.vec_fmt,
            vm[:, 5], self.vec_salts), domain=DOM_VEC, B=B)
        nn = len(self.norm_ex_biased)
        nb = c["norm_base"]
        leaves[nb:nb + nn] = P2M.sponge_hash_batch(np.stack([self.norm_leaf_words(i) for i in range(nn)]),
                                                   domain=DOM_NORM, B=B)
        ve = c["v_eff"]
        for v0 in range(0, ve, 8192):
            v1 = min(ve, v0 + 8192)
            tids = np.arange(v0, v1, dtype=np.int64)
            leaves[c["embed_base"] + v0:c["embed_base"] + v1] = P2M.sponge_hash_batch(encode_vocab_row_words_batch(
                menv, self.embed_i16[v0:v1], c["embed_base"] + tids, tids, c["e_emb_biased"], self.embed_salts[v0:v1]),
                domain=DOM_EMB, B=B)
            leaves[c["lm_head_base"] + v0:c["lm_head_base"] + v1] = P2M.sponge_hash_batch(encode_vocab_row_words_batch(
                menv, self.lm_head_i16[v0:v1], c["lm_head_base"] + tids, tids, c["e_lm_biased"], self.lm_salts[v0:v1]),
                domain=DOM_LM, B=B)
        rp = c["max_rope_pos"]
        ridx = np.arange(rp, dtype=np.int64)
        leaves[c["rope_base"]:c["rope_base"] + rp] = P2M.sponge_hash_batch(encode_rope_leaf_words_batch(
            menv, c["rope_base"] + ridx, ridx, self.rope_cos_q13, self.rope_sin_q13, self.rope_salts), domain=DOM_ROPE, B=B)
        for li in range(len(self.layer_meta)):
            leaves[self.lmeta_base + li] = P2M.sponge_hash_words(self.layer_leaf_words(li), domain=DOM_MOE_LAYER, B=B)[0]
        leaves[menv.cfg_leaf_idx] = P2M.sponge_hash_words(self.cfg_leaf_words(), domain=DOM_MOE_CFG, B=B)[0]
        return leaves

    @classmethod
    def build_from_safetensors(cls, model_dir: str | Path, menv: ModelEnvelope, *, max_layers: int = 64,
                               max_rope_pos: int = 16, sys_tokens: list[int] | None = None,
                               tool_end_id: int | None = None, think_end_id: int | None = None,
                               priv_max_cot: int = 256, B=None,
                               _force_lazy_tiles: bool = False) -> "MoEModelCommitment":
        meta, read_layer, read_tail, cov = _stream_moe_logical_model(model_dir)
        dig = compute_safetensors_native_digest_fp2_numpy(model_dir)
        stream_model = dict(
            meta, layers=(read_layer(li) for li in range(meta["n_layers"])),
            _read_tail=read_tail, _stream_model_dir=Path(model_dir),
        )
        obj = cls.build_from_logical(stream_model, menv, max_layers=max_layers, max_rope_pos=max_rope_pos,
                                     native_digest_fp2=dig, sys_tokens=sys_tokens, tool_end_id=tool_end_id,
                                     think_end_id=think_end_id, priv_max_cot=priv_max_cot, B=B,
                                     _force_lazy_tiles=_force_lazy_tiles)
        rep = cov.report()
        if rep["gaps"]:
            raise ValueError(f"checkpoint tensors not covered exactly once: {rep['gaps'][:5]}")
        return obj

    # ---------------------------------------------------------------- openings / accessors
    def open_tile(self, leaf_idx: int) -> dict:
        sibs, dirs = self.tree.open(int(leaf_idx))
        tm = self.tile_meta[leaf_idx]
        return {
            "leaf_idx": int(leaf_idx), "w_tile": self.tiles_i16[leaf_idx].astype(np.int64), "op_kind": int(tm[0]),
            "layer": int(tm[1]), "row_slice": int(tm[2]), "k_chunk": int(tm[3]), "ew_biased": int(tm[4]),
            "fmt_code": int(tm[5]), "s_k_chunks": int(tm[6]), "expert": int(self.tile_expert[leaf_idx]),
            "eb_biased": int(self.tile_bias_eb[leaf_idx]), "bias_tile": self.tile_bias_i16[leaf_idx].astype(np.int64),
            "salt": self.tile_salts[leaf_idx], "siblings": sibs, "dir_bits": dirs,
        }

    # Dense-ABI view (attention / embedding / generation sublayers + trace builder)
    open_proj_tile = open_tile

    def proj_leaf_idx(self, layer: int, op_kind: int, row_slice: int, k_chunk: int = 0) -> int:
        g = self.geom
        off = {OP_Q: g.q_off, OP_K: g.k_off, OP_V: g.v_off, OP_O: g.o_off}[int(op_kind)]
        return int(layer) * g.tiles_per_layer + off + int(row_slice) + int(k_chunk)

    def open_norm(self, norm_slot: int) -> dict:
        leaf_idx = self.geom.norm_base + int(norm_slot)
        sibs, dirs = self.tree.open(leaf_idx)
        return {
            "leaf_idx": leaf_idx, "gamma_main": self.norm_gamma_main[norm_slot].astype(np.int64),
            "e_x_biased": int(self.norm_ex_biased[norm_slot]), "q_gamma": self.norm_q_gamma[norm_slot].astype(np.int64),
            "k_gamma": self.norm_k_gamma[norm_slot].astype(np.int64), "e_q_biased": int(self.norm_eq_biased[norm_slot]),
            "e_k_biased": int(self.norm_ek_biased[norm_slot]), "attn_win": int(self.norm_attn_win[norm_slot]),
            "salt": self.norm_salts[norm_slot], "siblings": sibs, "dir_bits": dirs,
        }

    def open_rope(self, pos: int) -> dict:
        leaf_idx = self.geom.rope_base + int(pos)
        sibs, dirs = self.tree.open(leaf_idx)
        return {"leaf_idx": leaf_idx, "pos": int(pos), "cos_q13": self.rope_cos_q13[pos].astype(np.int64),
                "sin_q13": self.rope_sin_q13[pos].astype(np.int64), "salt": self.rope_salts[pos],
                "siblings": sibs, "dir_bits": dirs}

    def _open_row(self, base: int, arr, salts, e_b: int, tok_id: int) -> dict:
        leaf_idx = base + int(tok_id)
        sibs, dirs = self.tree.open(leaf_idx)
        row = np.zeros(self.menv.k_tile, dtype=np.int64)
        row[:arr.shape[1]] = arr[tok_id]
        return {"leaf_idx": leaf_idx, "tok_id": int(tok_id), "row": row, "e_biased": int(e_b), "salt": salts[tok_id],
                "siblings": sibs, "dir_bits": dirs}

    def open_embed_row(self, tok_id: int) -> dict:
        return self._open_row(self.geom.embed_base, self.embed_i16, self.embed_salts, self.geom.e_emb_biased, tok_id)

    def open_lm_row(self, tok_id: int) -> dict:
        return self._open_row(self.geom.lm_head_base, self.lm_head_i16, self.lm_salts, self.geom.e_lm_biased, tok_id)

    def open_cfg(self) -> tuple[np.ndarray, np.ndarray]:
        return self.tree.open(self.menv.cfg_leaf_idx)

    def open_layer(self, li: int) -> dict:
        sibs, dirs = self.tree.open(self.lmeta_base + int(li))
        return {"leaf_idx": self.lmeta_base + int(li), "meta": dict(self.layer_meta[li]),
                "words": self.layer_leaf_words(li), "siblings": sibs, "dir_bits": dirs}

    def open_vec(self, vi_abs: int) -> dict:
        vi = int(vi_abs) - self.cfg_vals["vec_base"]
        sibs, dirs = self.tree.open(int(vi_abs))
        vm = self.vec_meta[vi]
        return {"leaf_idx": int(vi_abs), "vals": self.vec_i16[vi].astype(np.int64), "vkind": int(vm[0]),
                "layer": int(vm[1]), "sub": int(vm[2]), "chunk": int(vm[3]), "e_biased": int(vm[4]),
                "n_chunks": int(vm[5]), "fmt": int(self.vec_fmt[vi]), "words": self.vec_leaf_words(vi),
                "siblings": sibs, "dir_bits": dirs}

    def tile_words(self, leaf_idx: int) -> np.ndarray:
        return self._tile_words(int(leaf_idx), int(leaf_idx) + 1)[0]

    def expert_tile_idx(self, li: int, shared: bool, kind: str, expert: int, row: int, chunk: int = 0) -> int:
        """Leaf index of a routed-expert (`shared=False`) or shared / dense-MLP (`shared=True`) tile;
        `kind` in {"gate", "up", "down"} (exactly the in-circuit leaf-index formula)."""
        lm = self.layer_meta[li]
        if shared:
            base, nff, sk = lm["l_base"] + lm["soff"], lm["nff_s"], lm["sk_s"]
        else:
            base, nff, sk = lm["l_base"] + lm["eoff"] + int(expert) * lm["tpe"], lm["nff_e"], lm["sk_e"]
        if kind == "gate":
            return base + int(row)
        if kind == "up":
            return base + nff + int(row)
        return base + 2 * nff + int(row) * sk + int(chunk)

    def _mat(self, i0: int, n_rs: int, sk: int) -> np.ndarray:
        n = n_rs * sk
        return _dequant_tiles_to_matrix(self.tiles_i16[i0:i0 + n], self.tile_meta[i0:i0 + n, 4], n_rs, sk, self.menv)

    def expert_matrices(self, li: int, which: str, expert: int = 0) -> dict:
        """Dequantised committed (gate, up, down) matrices INCLUDING the folded bias column (`[:, in_dim]`)."""
        cache = getattr(self, "_exp_mat_cache", None)
        if cache is None:
            cache = self._exp_mat_cache = {}
        key = (int(li), which, int(expert))
        hit = cache.get(key)
        if hit is not None:
            return hit
        lm = self.layer_meta[li]
        sh = which == "shared"
        nff = lm["nff_s"] if sh else lm["nff_e"]
        sk = lm["sk_s"] if sh else lm["sk_e"]
        i_g = self.expert_tile_idx(li, sh, "gate", expert, 0)
        res = {"gate": self._mat(i_g, nff, 1), "up": self._mat(i_g + nff, nff, 1),
               "down": self._mat(i_g + 2 * nff, self.cfg_vals["d_model"] // self.menv.t_o, sk)}
        # bounded-RAM LRU (dense 8B layers are ~1.4 GiB of float64 each): evict oldest beyond `_EXP_MAT_CACHE_BYTES`
        nb = sum(int(v.nbytes) for v in res.values())
        cap = _exp_mat_cache_bytes()
        while cache and sum(sum(int(v.nbytes) for v in c.values()) for c in cache.values()) + nb > cap:
            cache.pop(next(iter(cache)))
        cache[key] = res
        return res

    def attn_matrices(self, li: int) -> dict:
        """Dequantised committed attention matrices (rotary-pair q/k rows) + dequantised biases (or None)."""
        g, t_o = self.geom, self.menv.t_o
        out = {}
        for nm, op, rows in (("q", OP_Q, g.d_q), ("k", OP_K, g.d_kv), ("v", OP_V, g.d_kv), ("o", OP_O, g.d_model)):
            i0 = self.proj_leaf_idx(li, op, 0)
            n_rs = rows // t_o
            out[nm] = self._mat(i0, n_rs, 1)[:rows]
            eb = int(self.tile_bias_eb[i0])
            out[nm + "_bias"] = None if eb == 0 else (
                self.tile_bias_i16[i0:i0 + n_rs].reshape(-1).astype(np.float64) * math.ldexp(1.0, -(eb - SCALE_EXP_BIAS)))
        return out

    def mla_matrices(self, li: int) -> dict:
        """Dequantised committed MLA matrices of layer `li` (`attn_kind == 1`): `q` (`q_proj`, `q_lora_rank == 0`) or
        `q_a` / `q_b`, `kv_a` (`kv_a_proj_with_mqa`: `kv_lora_rank` latent rows then `qk_rope` rows), `kv_b`
        (per head `qk_nope` K rows then `v_head_dim` V rows) and the head-stride-padded `o`, plus the RMSNorm-ready
        latent gains (`*_ln_rms`, `(gamma_i16, e_x_biased)`)."""
        lm, t_o, c = self.layer_meta[li], self.menv.t_o, self.cfg_vals
        nq, d = int(c["n_q_heads"]), int(c["d_model"])
        nope, rope, v, kvl, ql = (int(c[k]) for k in ("qk_nope_head_dim", "qk_rope_head_dim", "v_head_dim",
                                                         "kv_lora_rank", "q_lora_rank"))
        hd = nope + rope
        base = int(lm["attn_base"])
        out = {}

        def _m(off, rows):
            return self._mat(base + off, -(-rows // t_o), 1)[:rows]

        if ql:
            out["q_a"], out["q_b"] = _m(lm["q_a_off"], ql), _m(lm["q_b_off"], nq * hd)
        else:
            out["q"] = _m(lm["q_off"], nq * hd)
        out["kv_a"] = _m(lm["kv_a_off"], kvl + rope)
        out["kv_b"] = _m(lm["kv_b_off"], nq * (nope + v))
        out["o"] = _m(lm["o_off"], d)
        for nm, vk in (("q_a_ln_rms", VK_Q_A_LN), ("kv_a_ln_rms", VK_KV_A_LN)):
            vi = self.vec_rms_idx.get((vk, li))
            if vi is not None:
                r = vi - c["vec_base"]
                out[nm] = (self.vec_i16[r].astype(np.int64), int(self.vec_meta[r, 4]))
        out.update(nope=nope, rope=rope, v=v, kv_lora=kvl, q_lora=ql, head_dim=hd)
        return out

    def router_matrix(self, li: int) -> np.ndarray:
        cache = getattr(self, "_rt_mat_cache", None)
        if cache is None:
            cache = self._rt_mat_cache = {}
        key = int(li)
        hit = cache.get(key)
        if hit is not None:
            return hit
        lm = self.layer_meta[li]
        res = self._mat(lm["l_base"] + lm["router_off"], MOE_E_PAD // self.menv.t_o, 1)
        if len(cache) >= 64:
            cache.clear()
        cache[key] = res
        return res

    def rbias_vector(self, li: int) -> np.ndarray:
        lm = self.layer_meta[li]
        i = lm["l_base"] + lm["rbias_off"]
        return self.tiles_i16[i].astype(np.float64).reshape(-1) * math.ldexp(1.0, -(int(self.tile_meta[i, 4]) - SCALE_EXP_BIAS))

    def vec_values(self, vk: int, li: int) -> np.ndarray | None:
        m = (self.vec_meta[:, 0] == vk) & (self.vec_meta[:, 1] == li) & (self.vec_fmt != FORMAT_RMS_GAMMA)
        if not np.any(m):
            return None
        rows = np.flatnonzero(m)
        return np.concatenate([self.vec_i16[r].astype(np.float64) * math.ldexp(1.0, -(int(self.vec_meta[r, 4]) - SCALE_EXP_BIAS))
                               for r in rows])

    def serving_header(self) -> "MoEModelCommitment":
        """Compact serving-only copy retaining `model_id`, `geom`, `menv`, `cfg_vals`, per-layer descriptors,
        `sys_tokens`, RoPE tables, norm metadata, vector leaves and `lm_head_i16[:1]` (everything the online `C_pre`
        trace-root builder reads), omitting the multi-GiB weight tiles, vocabulary rows and Merkle tree levels."""
        import copy
        hdr = copy.copy(self)
        e_u64 = np.empty((0, 4), dtype=np.uint64)
        hdr.tiles_i16 = np.empty((0, self.menv.t_o, self.menv.k_tile), dtype=np.int16)
        hdr.tile_meta = np.empty((0, 7), dtype=np.int64)
        hdr.tile_expert = np.empty((0,), dtype=np.int64)
        hdr.tile_salts = e_u64
        hdr.tile_bias_eb = np.empty((0,), dtype=np.int64)
        hdr.tile_bias_i16 = np.empty((0, self.menv.t_o), dtype=np.int16)
        hdr.embed_i16 = np.empty((0, self.menv.k_tile), dtype=np.int16)
        hdr.embed_salts = e_u64
        hdr.lm_head_i16 = np.asarray(self.lm_head_i16[:1]).copy()
        hdr.lm_salts = e_u64
        hdr.tree = P2M.Poseidon2Tree(depth=self.tree.depth, n_leaves=self.tree.n_leaves,
                                     levels=[e_u64 for _ in range(self.tree.depth)]
                                     + [np.asarray(self.tree.levels[self.tree.depth]).copy()])
        for attr in ("_exp_mat_cache", "_rt_mat_cache"):
            if hasattr(hdr, attr):
                setattr(hdr, attr, {})
        return hdr

    def salts(self) -> dict:
        return {"tile": self.tile_salts, "vec": self.vec_salts, "norm": self.norm_salts, "emb": self.embed_salts,
                "lm": self.lm_salts, "rope": self.rope_salts, "layer": self.layer_salts, "cfg": self.cfg_salt_fp4}

    # ---------------------------------------------------------------- reconciliation
    def verify_leaf_manifest_against_safetensors(self, model_dir: str | Path, *, B=None) -> dict:
        """Scalar-for-scalar reconciliation against the raw `bf16` / `fp8` / `mxfp4` shards:
          1. recompute the raw-byte native digest and match the private cfg leaf;
          2. re-decode 100% of every native tensor (FP8 x block `scale_inv`, MXFP4 nibbles x UE8M0 scales, biases,
             sinks, norms ...), verifying EVERY scalar is consumed exactly once (0 gaps, 0 overlaps);
          3. re-tile / re-quantise everything layer-by-layer and compare every committed array element-by-element
             (attention / FFN tiles, attention bias words, vectors, dense-ABI norm leaves, embed / lm_head rows,
             private layer descriptors);
          4. rebuild the whole Poseidon2 tree from scratch and require `rebuilt_root == model_id`."""
        dig = compute_safetensors_native_digest_fp2_numpy(model_dir)
        exp_dig = ((int(dig[0]) % P), (int(dig[1]) % P))
        if exp_dig != tuple(self.native_digest_fp2):
            raise ValueError(f"native safetensors digest mismatch: {exp_dig} != {self.native_digest_fp2}")
        meta, read_layer, read_tail, cov = _stream_moe_logical_model(model_dir)
        nL = int(meta["n_layers"])
        if nL != len(self.layer_meta):
            raise ValueError(f"n_layers mismatch: {nL} != {len(self.layer_meta)}")
        stream_model = dict(
            meta, layers=(read_layer(li) for li in range(nL)),
            _read_tail=read_tail, _stream_model_dir=Path(model_dir),
        )
        g = self.geom
        rebuilt = MoEModelCommitment.build_from_logical(
            stream_model, self.menv, max_layers=self.max_layers, max_rope_pos=self.cfg_vals["max_rope_pos"],
            native_digest_fp2=dig, salts=self.salts(), sys_tokens=self.sys_tokens, tool_end_id=g.tool_end_id,
            think_end_id=g.think_end_id, priv_max_cot=g.priv_max_cot, B=B, _ref=self)
        rep = cov.report()
        if rep["gaps"]:
            raise ValueError(f"safetensors coverage gaps/duplicates in tensors: {rep['gaps'][:5]}")
        if rebuilt.model_id != self.model_id:
            raise ValueError("rebuilt Poseidon2 Merkle root does not match self.model_id")
        n_exp = sum(int(m["n_experts"]) for m in self.layer_meta)
        return {
            "n_safetensors_tensors": cov.n_tensors,
            "hf_total_scalars": rep["total"],
            "manifest_reconciled_scalars": rep["total"],
            "value_verified_scalars": rep["total"],
            "native_digest_verified": True,
            "merkle_root_rebuilt_verified": True,
            "n_routed_experts_committed": n_exp,
            "coverage_pct": 100.0,
            "gaps_or_overlaps": 0,
        }
