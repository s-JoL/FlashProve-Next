# SPDX-License-Identifier: Apache-2.0
"""Read-only, file-backed prover inputs and conditional sampling budgets."""

from dataclasses import asdict, fields
from fractions import Fraction
from math import prod
from operator import index
from pathlib import Path
import json
import os
import stat
from tempfile import TemporaryDirectory

import numpy as np

from ..backend.field import P
from ..circuit.poseidon2_merkle import Poseidon2Tree, WORDS_PER_PERM
from .full_model_commit import MoEModelCommitment, ModelEnvelope, PrivateModelGeometry, _LazyLayerTileStore
from .full_trace_commit import FullInferenceEnvelope, FullTraceCommitment, KV_PAGE_TOKS


_MODEL_FILES = {name: name + ".bin" for name in ("embed_i16", "lm_head_i16")}


def _private_create(path):
    return os.fdopen(os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb")


def _private_open(path):
    file = os.fdopen(os.open(path, os.O_RDONLY | os.O_NOFOLLOW), "rb")
    info = os.fstat(file.fileno())
    if (not stat.S_ISREG(info.st_mode) or stat.S_IMODE(info.st_mode) != 0o600
            or info.st_uid != os.getuid()):
        file.close()
        raise ValueError(f"Expected a regular 0600 archive file at {path}")
    return file


def _write_array(file, array):
    dtype = array.dtype.newbyteorder("<")
    if dtype.kind not in "iufb":
        raise ValueError(f"Unsupported archive dtype {dtype}")
    record = [file.tell(), dtype.str, list(array.shape)]
    for chunk in np.nditer(array, flags=["external_loop", "buffered", "zerosize_ok"],
                           op_dtypes=[dtype], order="C", buffersize=131072):
        file.write(chunk.tobytes())
    return record


def _read_array(file, record):
    offset, dtype, shape = record
    dtype = np.dtype(dtype)
    if dtype.kind not in "iufb" or offset < 0 or any(n < 0 for n in shape):
        raise ValueError("Invalid array metadata")
    size = prod(shape) * dtype.itemsize
    if offset + size > os.fstat(file.fileno()).st_size:
        raise ValueError("Truncated archive array")
    if size:
        return np.memmap(file, dtype=dtype, mode="r", shape=tuple(shape), offset=offset)
    array = np.empty(shape, dtype=dtype)
    array.flags.writeable = False
    return array


def _save(source, dir_path, filenames, array_file, scalars):
    path = Path(dir_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=f".{path.name}-", dir=path.parent) as staging:
        _write_archive(source, Path(staging), filenames, array_file, scalars)
        # A published nonempty directory cannot be replaced by rename.
        os.rename(staging, path)


def _write_archive(source, path, filenames, array_file, scalars):
    metadata = {"version": 1, "scalars": scalars, "arrays": {}}
    with _private_create(path / array_file) as file:
        for field in fields(source):
            name = field.name
            value = getattr(source, name)
            if isinstance(value, np.ndarray):
                if name in filenames:
                    with _private_create(path / filenames[name]) as dedicated:
                        metadata["arrays"][name] = _write_array(dedicated, value)
                else:
                    metadata["arrays"][name] = _write_array(file, value)
    with _private_create(path / "tree_levels.bin") as file:
        metadata["levels"] = [_write_array(file, level) for level in source.tree.levels]
    with _private_create(path / "meta.json") as file:
        file.write(json.dumps(metadata, separators=(",", ":")).encode("utf-8"))


def _load(cls, dir_path, filenames, array_file):
    path = Path(dir_path)
    with _private_open(path / "meta.json") as file:
        metadata = json.load(file)
    if metadata["version"] != 1:
        raise ValueError("Unsupported archive version")
    scalars = metadata["scalars"]
    lazy_ref = None
    if "menv" in scalars:
        if scalars.pop("kind", None) != "moe_v1":
            raise ValueError("Unsupported model archive kind")
        scalars["menv"] = ModelEnvelope(**scalars["menv"])
        geom = scalars["geom"]
        geom["native_ckpt_digest_fp2"] = tuple(geom["native_ckpt_digest_fp2"])
        scalars["geom"] = PrivateModelGeometry(**geom)
        scalars["native_digest_fp2"] = tuple(scalars["native_digest_fp2"])
        scalars["vec_rms_idx"] = {(a, b): c for a, b, c in scalars["vec_rms_idx"]}
        lazy_ref = scalars.pop("lazy_tiles", None)
        depth = scalars["menv"].weight_tree_depth
    else:
        env = scalars["env"]
        env["menv"] = ModelEnvelope(**env["menv"])
        scalars["env"] = FullInferenceEnvelope(**env)
        scalars["salt_seed"] = bytes.fromhex(scalars["salt_seed"])
        depth = scalars["env"].trace_tree_depth
    arrays = {}
    with _private_open(path / array_file) as file:
        for name, record in metadata["arrays"].items():
            if name in filenames:
                with _private_open(path / filenames[name]) as dedicated:
                    arrays[name] = _read_array(dedicated, record)
            else:
                arrays[name] = _read_array(file, record)
    if lazy_ref is not None:
        arrays["tiles_i16"] = _LazyLayerTileStore(
            Path(lazy_ref["model_dir"]), scalars["menv"], scalars["n_tiles"], lazy_ref["tpl_a"],
            [tuple(r) for r in lazy_ref["ffn_ranges"]], max_cached_layers=int(lazy_ref.get("max_cached_layers", 2)))
    with _private_open(path / "tree_levels.bin") as file:
        levels = [_read_array(file, record) for record in metadata["levels"]]
    if len(levels) != depth + 1 or any(
        level.shape != (1 << (depth - i), 4) or level.dtype != np.dtype("<u8")
        for i, level in enumerate(levels)
    ):
        raise ValueError("Invalid archive tree geometry")
    return cls(**scalars, **arrays, tree=Poseidon2Tree(depth, 1 << depth, levels))


def _jsonable(v):
    if isinstance(v, dict):
        return {str(k): _jsonable(x) for k, x in v.items()}
    if isinstance(v, (list, tuple)):
        return [_jsonable(x) for x in v]
    if isinstance(v, (np.integer,)):
        return int(v)
    if isinstance(v, (np.floating,)):
        return float(v)
    return v


class MmapModelCommitmentStore(MoEModelCommitment):
    """Persist a trusted unified commitment (`MoEModelCommitment`) and reuse its opening routines read-only.

    Every array field is memory-mapped from a `0600` archive; a streamed (`_LazyLayerTileStore`) tile store is persisted
    as its checkpoint reference (tiles re-derived bit-identically on demand), never materialised."""

    @staticmethod
    def save_from_commitment(mc, dir_path):
        lazy = isinstance(mc.tiles_i16, _LazyLayerTileStore)
        scalars = {"kind": "moe_v1", "menv": asdict(mc.menv), "geom": asdict(mc.geom),
                   "sys_tokens": [int(token) for token in mc.sys_tokens], "max_layers": int(mc.max_layers),
                   "cfg_vals": _jsonable(mc.cfg_vals), "native_digest_fp2": [int(x) for x in mc.native_digest_fp2],
                   "layer_meta": _jsonable(mc.layer_meta), "n_tiles": int(mc.n_tiles),
                   "vec_rms_idx": [[int(k[0]), int(k[1]), int(v)] for k, v in mc.vec_rms_idx.items()]}
        if lazy:
            ts = mc.tiles_i16
            scalars["lazy_tiles"] = {"model_dir": str(ts._dir), "tpl_a": int(ts._tpl_a),
                                     "ffn_ranges": [[int(a), int(b)] for a, b in zip(ts._ffn_starts, ts._ffn_ends)],
                                     "max_cached_layers": int(ts._max_cached)}
        _save(mc, dir_path, _MODEL_FILES, "tiles_i16.bin", scalars)

    @classmethod
    def open_readonly(cls, dir_path):
        return _load(cls, dir_path, _MODEL_FILES, "tiles_i16.bin")


class StreamingTraceArchive(FullTraceCommitment):
    """Store trace arrays at their original precision with lazy file-backed access."""

    _RUNTIME_ONLY = ("tree", "mc_ref", "moe_rec", "ffn_ids")

    @staticmethod
    def save_from_commitment(trace, dir_path):
        import copy
        src = copy.copy(trace)
        ids = trace.ffn_ids or []
        k_max = max([np.asarray(x).shape[1] for x in ids if x is not None] or [1])
        packed = np.full((len(ids), trace.n_exec, k_max), -2, dtype=np.int64)     # -2 = no expert ids (dense layer)
        for l, x in enumerate(ids):
            if x is not None:
                packed[l, :, :np.asarray(x).shape[1]] = np.asarray(x)
        src.ffn_ids = packed
        scalars = {field.name: getattr(trace, field.name)
                   for field in fields(trace)
                   if field.name not in StreamingTraceArchive._RUNTIME_ONLY
                   and not isinstance(getattr(trace, field.name), np.ndarray)}
        scalars["env"] = asdict(trace.env)
        scalars["salt_seed"] = trace.salt_seed.hex()
        _save(src, dir_path, {}, "trace_pages.bin", scalars)

    @classmethod
    def open_readonly(cls, dir_path, mc=None):
        """Re-open a trace archive; pass the model commitment `mc` to re-enable the lazy FFN records."""
        from .unified_trace import _LazyRec
        tr = _load(cls, dir_path, {}, "trace_pages.bin")
        packed = getattr(tr, "ffn_ids", None)
        if isinstance(packed, np.ndarray):
            tr.ffn_ids = [None if np.all(packed[l] == -2) else np.asarray(packed[l]) for l in range(packed.shape[0])]
        tr.mc_ref = mc
        tr.moe_rec = _LazyRec(tr)
        return tr


class LongContextProfileRegistry:
    """Construct public envelopes for declared layer and head capacities."""

    @staticmethod
    def envelope(profile, *, max_layers=64, max_q_heads=64, max_kv_heads=64,
                 menv=None, m_attn=8, m_mlp=16, m_gen=16):
        t_pad = {"4k": 4096, "16k": 16384, "32k": 32768}[profile]
        if max_layers < 1 or not 1 <= max_kv_heads <= max_q_heads:
            raise ValueError("Invalid layer or head capacity")
        menv = ModelEnvelope() if menv is None else menv
        # The last emitted token has no forward row, but enters history.
        max_gen = t_pad + 1
        hist_blocks = (max_gen + WORDS_PER_PERM - 1) // WORDS_PER_PERM
        quarter_min = max(
            t_pad * (max_layers + 1),
            t_pad * max_layers * 9 * menv.s_k_max,      # unified slot-indexed FFN quadrant (8 routed + 1 shared)
            2 * (t_pad // KV_PAGE_TOKS) * max_layers * max_kv_heads,
            2 * t_pad * max_layers * max_kv_heads,
            2 * t_pad * max_layers * max_q_heads,
            2 * max_gen,
        )
        return FullInferenceEnvelope(
            menv=menv, t_pad=t_pad, m_emb=t_pad, max_q_heads=max_q_heads,
            tok_bits=(t_pad + 65).bit_length(), hist_blocks=hist_blocks,
            trace_tree_depth=2 + (quarter_min - 1).bit_length(),
            m_attn=m_attn, m_mlp=m_mlp, m_gen=m_gen,
        )


class SoundnessProfileBudget:
    """Exact rational arithmetic for a conditional union bound.

    Each sigma lower-bounds the detectable fraction of complete draws in
    the named stratum, including every nested selection. The miss term
    covers a violation in any one applicable pool. The mapping parameter
    is an assumed joint total-variation bound, and algebraic_degree_sum
    includes all algebraic terms, including PCS folding and reductions.
    The PCS query term covers the main and dedicated Libra chains. The
    grinding multiplier applies to the sampling miss term under the stated
    sampling and binding assumptions.
    """

    def __init__(self, m_attn, m_mlp, m_gen, q_pcs):
        m_attn, m_mlp, m_gen, q_pcs = map(index, (m_attn, m_mlp, m_gen, q_pcs))
        if any(m < 2 or m % 2 for m in (m_attn, m_mlp)) or m_gen < 2 or q_pcs < 128:
            raise ValueError("Expected even attention/MLP counts, at least two generation draws, and 128 PCS queries")
        self.m_attn, self.m_mlp, self.m_gen, self.q_pcs = m_attn, m_mlp, m_gen, q_pcs

    def miss_table_by_sigma(self, q_grind=1):
        q_grind = index(q_grind)
        if q_grind < 1:
            raise ValueError("q_grind must be positive")
        draws = min(self.m_attn // 2, self.m_mlp // 2, self.m_gen)
        return {sigma: min(Fraction(1), q_grind * (1 - sigma) ** draws)
                for sigma in (Fraction(1, 2), Fraction(1, 4), Fraction(1, 10), Fraction(1, 36))}

    def escape_bound(self, sigma_prefill, sigma_decode, sigma_gen, *,
                     seed_bias_bits, algebraic_degree_sum, q_grind: int = 1):
        q_grind = index(q_grind)
        if q_grind < 1:
            raise ValueError("q_grind must be positive")
        fractions = tuple(map(Fraction, (sigma_prefill, sigma_decode, sigma_gen)))
        if any(not 0 <= sigma <= 1 for sigma in fractions):
            raise ValueError("Detectable fractions must lie in [0, 1]")
        seed_bias_bits, algebraic_degree_sum = map(index, (seed_bias_bits, algebraic_degree_sum))
        if min(seed_bias_bits, algebraic_degree_sum) < 0:
            raise ValueError("Budget inputs must be nonnegative")
        checks = min(self.m_attn, self.m_mlp) // 2
        miss = max((1 - sigma) ** draws
                   for sigma, draws in zip(fractions, (checks, checks, self.m_gen)))
        miss = min(Fraction(1), q_grind * miss)
        field_mass = (Fraction(1, P) + Fraction(1, 1 << 128)) ** 3
        return min(Fraction(1), miss + Fraction(1, 1 << seed_bias_bits)
                   + algebraic_degree_sum * field_mass + 2 * Fraction(9, 16) ** self.q_pcs)


FAST_DEV = SoundnessProfileBudget(8, 16, 16, 128)
HASH_GRADE_40 = SoundnessProfileBudget(84, 84, 42, 128)
HASH_GRADE_80 = SoundnessProfileBudget(164, 164, 82, 128)

EXT_HASH_40 = HASH_GRADE_40
NI_GRIND_40 = SoundnessProfileBudget(210, 210, 105, 128)
