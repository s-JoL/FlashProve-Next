# SPDX-License-Identifier: Apache-2.0
"""`FPN2` Relation 2 (`LLM_INFERENCE_V2`) canonical `CircuitDesc` compiler and fixed-size container prover.

Bit-exact counterpart of `core/src/relation2.rs` (`fpn-verify --circuit-desc desc.bin --circuit-root HEX64`):
  * Compiles a `dsl.Circuit` (Phase-1 vectors + lookups + zerochecks/sumzeros, no ad-hoc JSON rounds)
    into a canonical binary `CircuitDesc` whose 32-byte `circuit_desc_root = B256("FPN2-CDESC-v2", desc)`
    is pinned by the verifier;
  * Proves the circuit using `multi_gkr` (0 Phase-2 commitments!) + Libra Sumchecks + `multi_pcs`
    (single-chain multi-size rate-1/8 coset-4 folded ZK-Basefold);
  * Packs the exact fixed-size zero-padded `FPN2` container (`fpn2-llm-std-v1`, `C_p = 8,388,608` B = 8 MiB)
    with ZERO inner length headers, ZERO compression, and ZERO JSON in the transcript.
"""
from __future__ import annotations

import hashlib
import marshal
import struct
import threading
import time
from collections import OrderedDict
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass, field

import numpy as np

from ..circuit import dsl as Z
from . import batch_ops as BO
from . import folded_engine as FE
from . import multi_gkr as MG
from . import multi_pcs as MP
from .field import CPU, ONE, P, ZERO, hadd, hf, hmul, hsub
from .fpn2 import Fpn2Transcript, LABEL_V2, enc3, enc3s, header, profile_id

DESC_MAGIC = b"FPN2DESC"
PUB_MAGIC = b"FPN2PUB\x00"
DESC_VERSION = 1
DESC_VERSION_V2 = 2
PERSONAL_CDESC = b"FPN2-CDESC-v2\x00\x00\x00"
PERSONAL_STMT = b"FPN2-STMT-v2\x00\x00\x00\x00"


def encode_public_inputs(vals: list[int] | tuple[int, ...] = (), seqs: list[list[int]] | tuple[tuple[int, ...], ...] = ()) -> bytes:
    """Canonical `FPN2PUB\\0` encoding matching `core/src/relation2.rs::decode_public_inputs`."""
    if not vals and not seqs:
        return b""
    out = bytearray(PUB_MAGIC)
    out += struct.pack("<H", len(vals))
    for v in vals:
        vi = int(v) % P
        out += struct.pack("<Q", vi)
    out += struct.pack("<H", len(seqs))
    for s in seqs:
        out += struct.pack("<I", len(s))
        for x in s:
            out += struct.pack("<Q", int(x) % P)
    return bytes(out)


class PublicAtom(Z.Pub):
    """Declarative symbolic reference to public `Fp` input `public_vals[idx]` (CircuitDesc v2 tag 10)."""

    def __init__(self, idx: int, value: int = 0):
        super().__init__(varmap=(), fixed=())
        self.idx = int(idx)
        self.value = hf(int(value) % P)
        self.key = ("pub", self.idx)

    def local_table(self, B):
        return B.eaddc(B.zeros_e(1), self.value)

    def _direct(self, B, nv, blk):
        return B.eaddc(B.zeros_e(1 << blk[1]), self.value)

    def local_mle(self, _z):
        return self.value


class PublicHornerAtom(Z.Pub):
    """Declarative symbolic reference to `Horner(public_seqs[seq_idx], Challenge(phase, ch_idx))` (tag 11)."""

    def __init__(self, seq_idx: int, phase: int, ch_idx: int, value=ZERO):
        super().__init__(varmap=(), fixed=())
        self.seq_idx = int(seq_idx)
        self.phase = int(phase)
        self.ch_idx = int(ch_idx)
        self.value = value
        self.key = ("pub_horner", self.seq_idx, self.phase, self.ch_idx)

    def local_table(self, B):
        return B.eaddc(B.zeros_e(1), self.value)

    def _direct(self, B, nv, blk):
        return B.eaddc(B.zeros_e(1 << blk[1]), self.value)

    def local_mle(self, _z):
        return self.value


class ChallengeAtom(Z.Pub):
    """Declarative symbolic reference to Fiat–Shamir Fp3 challenge `(phase, idx)` in Multi-Phase Relation 2 v2.

    The symbolic `(phase, idx)` encodes into `CircuitDesc` tag 9 BEFORE any witness is committed so `circuit_root`
    is 100% static; once phase `phase` is committed and `tr.squeeze_fp3()` runs, `.value` is bound for proving.
    """

    def __init__(self, phase: int, idx: int, value=ZERO):
        super().__init__(varmap=(), fixed=())
        self.phase = int(phase)
        self.idx = int(idx)
        self.value = value
        self.key = ("chal", self.phase, self.idx)

    def local_table(self, B):
        return B.eaddc(B.zeros_e(1), self.value)

    def _direct(self, B, nv, blk):
        return B.eaddc(B.zeros_e(1 << blk[1]), self.value)

    def local_mle(self, _z):
        return self.value

# Canonical `fpn2-llm-std-v1` profile (bit-exact with `core/src/profile.rs::LLM_STD_V1`)
LLM_STD_V1 = {
    "name": "fpn2-llm-std-v1",
    "security_tier": 1,
    "relation_id": 2,
    "security_bits": 100,
    "max_layers": 128,
    "max_hidden": 16384,
    "max_seq_len": 131072,
    "max_vocab": 262144,
    "max_new_tokens": 32768,
    "stop_ids": (151643, 151645),
    "n_vars": 0,
    "sc_degree": 0,
    "n_queries": 0,
    "c_p": 8 * 1024 * 1024,
}


def llm_profile_bytes(p: dict) -> bytes:
    """Exact 128-byte canonical profile encoding matching `core/src/profile.rs::Profile::canonical_bytes`."""
    b = bytearray(128)
    b[0:8] = b"FPN2PROF"
    b[8:10] = struct.pack("<H", 1)
    nm = p["name"].encode("ascii")
    b[10:10 + len(nm)] = nm
    b[42] = p["security_tier"]
    b[43] = p["relation_id"]
    b[44:46] = struct.pack("<H", p["security_bits"])
    b[46:66] = struct.pack(
        "<5I", p["max_layers"], p["max_hidden"], p["max_seq_len"], p["max_vocab"], p["max_new_tokens"]
    )
    sids = p["stop_ids"]
    b[66] = len(sids)
    for k, sid in enumerate(sids):
        b[67 + 4 * k:71 + 4 * k] = struct.pack("<I", sid)
    b[99] = p["n_vars"]
    b[100] = p["sc_degree"]
    b[101:103] = struct.pack("<H", p["n_queries"])
    b[103:111] = struct.pack("<Q", p["c_p"])
    return bytes(b)


def llm_profile_id(p: dict) -> bytes:
    return hashlib.blake2b(llm_profile_bytes(p), digest_size=32).digest()
def circuit_desc_root(raw_desc: bytes) -> bytes:
    return hashlib.blake2b(raw_desc, digest_size=32, person=PERSONAL_CDESC).digest()


def stmt_digest(stmt_bytes: bytes) -> bytes:
    return hashlib.blake2b(stmt_bytes, digest_size=32, person=PERSONAL_STMT).digest()


# ----------------------------------------------------------------------------- Binary encoders (exact match to relation2.rs)
def _enc_place(pl: FE.VecPlacement) -> bytes:
    return struct.pack("<HIB", pl.group_idx, pl.offset, pl.nbits)


def _enc_view_ref(atom: Z.View, pl: FE.VecPlacement) -> bytes:
    out = bytearray(_enc_place(pl))
    out += struct.pack("<i", int(atom.shift))
    out += struct.pack("<B", len(atom.varmap))
    for v in atom.varmap:
        if isinstance(v, tuple):
            out += struct.pack("<BB", 1, int(v[1]))
        else:
            out += struct.pack("<BB", 0, int(v))
    out += struct.pack("<B", len(atom.fixed))
    for var, bit in atom.fixed:
        out += struct.pack("<BB", int(var), int(bit))
    return bytes(out)


def _enc_atom_ast(atom, view_index_map: dict) -> bytes:
    cls_name = type(atom).__name__
    if getattr(atom, "kind", None) == "view" or isinstance(atom, Z.View):
        if atom.public:
            raise ValueError("PubVec views must be lowered to structured atoms or constants for Relation 2")
        return struct.pack("<BI", 1, view_index_map[atom.kid])
    if isinstance(atom, Z.EqZC) or cls_name == "EqZC":
        vs = list(atom.varmap)
        return struct.pack("<BB", 2, len(vs)) + bytes(int(v) for v in vs)
    if isinstance(atom, Z.SelLt) or cls_name == "SelLt":
        vs = list(atom.varmap)
        out = bytearray(struct.pack("<BB", 3, len(vs)))
        out += bytes(int(v) for v in vs)
        out += struct.pack("<QB", int(atom.n), len(atom.fixed))
        for var, bit in atom.fixed:
            out += struct.pack("<BB", int(var), int(bit))
        return bytes(out)
    if isinstance(atom, Z.IndexP) or cls_name == "IndexP":
        vs = list(atom.varmap)
        out = bytearray(struct.pack("<BB", 4, len(vs)))
        out += bytes(int(v) for v in vs)
        out += enc3(hf(int(atom.scale) % P))
        out += struct.pack("<B", len(atom.fixed))
        for var, bit in atom.fixed:
            out += struct.pack("<BB", int(var), int(bit))
        return bytes(out)
    if isinstance(atom, ChallengeAtom):
        return struct.pack("<BBH", 9, atom.phase, atom.idx)
    if isinstance(atom, PublicAtom):
        return struct.pack("<BH", 10, atom.idx)
    if isinstance(atom, PublicHornerAtom):
        return struct.pack("<BHBH", 11, atom.seq_idx, atom.phase, atom.ch_idx)
    raise ValueError(f"unsupported public atom in Relation 2 AST: {type(atom).__name__}")


def _fold_balanced_binop(nodes: list[bytes], op_byte: int) -> bytes:
    if len(nodes) == 1:
        return nodes[0]
    mid = len(nodes) // 2
    return struct.pack("<B", op_byte) + _fold_balanced_binop(nodes[:mid], op_byte) + _fold_balanced_binop(nodes[mid:], op_byte)


def _enc_lin_ast(lin: Z.Lin, view_index_map: dict, lin_cache: dict | None = None) -> bytes:
    if lin_cache is not None:
        hit = lin_cache.get(lin.key)
        if hit is not None:
            return hit
    parts = []
    if lin.const != ZERO:
        parts.append(struct.pack("<B", 0) + enc3(lin.const))
    for a, co in sorted(lin.items.values(), key=lambda t: repr(t[0].key)):
        node = _enc_atom_ast(a, view_index_map)
        if co != ONE:
            node = struct.pack("<B", 8) + enc3(co) + node
        parts.append(node)
    res = (struct.pack("<B", 0) + enc3(ZERO)) if not parts else _fold_balanced_binop(parts, 5)
    if lin_cache is not None:
        lin_cache[lin.key] = res
    return res


def _enc_ex_ast(ex: Z.Ex, view_index_map: dict, lin_cache: dict | None = None) -> bytes:
    term_nodes = []
    for c, f in ex.terms:
        if not f:
            term_nodes.append(struct.pack("<B", 0) + enc3(c))
            continue
        factors = []
        for l, p in f:
            ln = _enc_lin_ast(l, view_index_map, lin_cache)
            for _ in range(p):
                factors.append(ln)
        prod = _fold_balanced_binop(factors, 7)
        if c != ONE:
            prod = struct.pack("<B", 8) + enc3(c) + prod
        term_nodes.append(prod)
    if not term_nodes:
        return struct.pack("<B", 0) + enc3(ZERO)
    return _fold_balanced_binop(term_nodes, 5)


# ----------------------------------------------------------------------------- Prover + Container Packer
@dataclass
class Relation2Artifacts:
    container: bytes        # exact C_p-byte fixed-size FPN2 container
    desc: bytes             # canonical public CircuitDesc bytes
    circuit_root: bytes     # 32-byte BLAKE2b-256 of desc (pin for --circuit-root)
    stmt_digest: bytes      # 32-byte BLAKE2b-256 of canonical statement bytes
    body_used: int
    profile_name: str
    public_inputs: bytes = b""   # canonical FPN2PUB\0 public inputs (empty when n_public == 0)
    prover_engine: str = "python"  # "python" or "fpn_k1-<backend>" (drop-in Rust engine, see `k1_bridge`)
    timings: dict | None = None    # engine timings (fpn_k1 path)


MIN_STANDARD_QUERIES = 72
MIN_STANDARD_QUERIES_V2 = 128


def prove_relation2(
    cir,
    stmt_bytes: bytes,
    *,
    profile: dict = LLM_STD_V1,
    engine=None,
    queries: int = 72,
    gkr_masks: int = 8,
    gkr_max_s: int = 26,
    n_group: int | None = None,
    rng=None,
    _allow_weak_queries_for_test: bool = False,
) -> Relation2Artifacts:
    """Compile `cir` into canonical `CircuitDesc`, prove it with 0 Phase-2 commitments and 1 batched
    multi-size Coset-4 Basefold opening, and emit a fixed-size `FPN2` Relation 2 container verifiable
    directly by standalone Rust `fpn-verify --circuit-desc ... --circuit-root ... --stmt-digest ...`."""
    if cir.rounds:
        raise ValueError("Relation 2 direct container expects self-contained circuits without legacy cir.rounds")
    if profile["security_tier"] == 1 and queries < MIN_STANDARD_QUERIES and not _allow_weak_queries_for_test:
        raise ValueError(f"STANDARD profile requires queries >= {MIN_STANDARD_QUERIES}, got {queries}")

    # 1. Lookup multiplicities (Phase 1)
    for name in sorted(cir.lookups):
        Z._logup_mult(cir, cir.lookups[name], rng=rng)

    ph1 = [v for v in cir.vecs if v.phase == 1]
    if n_group is None:
        n_group = FE.choose_group_nbits(ph1, queries=queries, min_n=10)

    # 2. Pack & commit Phase-1 groups
    groups: list[MP.GroupCommitment] = []
    group_ns: list[int] = []
    placements: dict[int, FE.VecPlacement] = {}

    ph1_lists, ph1_pl, ph1_ns = FE.pack_phase_adaptive(ph1, n_group, queries, start_group_idx=0)
    placements.update(ph1_pl)
    for g_items, ng in zip(ph1_lists, ph1_ns):
        cap_g = MP.group_data_capacity(ng, queries)
        cells = FE._materialize_group_cells(g_items, cap_g)
        grp = MP.commit_data_group(ng, cells, queries=queries, engine=engine, rng=rng)
        groups.append(grp)
        group_ns.append(ng)

    FE._sync_vec_vals_from_groups(cir, groups, placements)

    # 3. Plan GKR batches & Sumchecks
    gkr_batches = FE.plan_unified_gkr_batches(cir, m_mask=gkr_masks, max_s=gkr_max_s)
    # For clean Relation-2 standalone AST, require all lookup numerators to be linear (no post-GKR sumzeros)
    for _glay, blks in gkr_batches:
        for blk in blks:
            if not blk.is_linear_num:
                raise ValueError(f"Relation 2 direct container requires linear lookup numerators (got {blk.name})")

    sizes = sorted(set(cir.zeros) | set(cir.sums))
    degs = {nv: Z._degree(cir, nv) for nv in sizes}

    # 4. Allocate & commit Mask vectors
    gkr_batch_masks = []
    gkr_aux_vecs = []
    sc_masks = {}
    mask_vecs = []
    for bi, (glay, _blks) in enumerate(gkr_batches):
        lc, ma, md = MG.sample_gkr_masks(glay, rng=rng)
        gkr_batch_masks.append((lc, ma, md))
        n_aux = glay.libra_coeff_count + 2 * glay.m_mask
        aux_nb = max(1, (n_aux - 1).bit_length())
        aux_v = cir.vec(f"mask:gkr_aux:{bi}", aux_nb, n_aux, phase=20, tail=0)
        aux_v.is_ext = True
        aux_arr = np.zeros((1 << aux_nb, 3), dtype=np.uint64)
        n_l, m_m = glay.libra_coeff_count, glay.m_mask
        aux_arr[:n_l] = lc
        aux_arr[n_l:n_l + m_m] = ma
        aux_arr[n_l + m_m:n_l + 2 * m_m] = md
        aux_v.vals = np.ascontiguousarray(aux_arr.T, dtype=np.uint64)
        gkr_aux_vecs.append(aux_v)
        mask_vecs.append(aux_v)

    for nv in sizes:
        D = degs[nv]
        cnt = nv * (D + 1)
        nb = max(1, (cnt - 1).bit_length())
        mv = cir.vec(f"mask:sc:{nv}", nb, cnt, phase=20, tail=0)
        mv.is_ext = True
        arr = np.zeros((1 << nb, 3), dtype=np.uint64)
        arr[:cnt] = MP._os_rand_fp3(cnt, rng=rng)
        mv.vals = np.ascontiguousarray(arr.T, dtype=np.uint64)
        sc_masks[nv] = mv
        mask_vecs.append(mv)

    mask_lists, mask_pl, mask_ns = FE.pack_phase_adaptive(mask_vecs, n_group, queries, start_group_idx=len(groups))
    placements.update(mask_pl)
    for g_items, ng in zip(mask_lists, mask_ns):
        cap_g = MP.group_data_capacity(ng, queries)
        cells = FE._materialize_group_cells(g_items, cap_g)
        grp = MP.commit_data_group(ng, cells, queries=queries, engine=engine, rng=rng)
        groups.append(grp)
        group_ns.append(ng)

    # 5. Build canonical binary `CircuitDesc` BEFORE starting transcript!
    n_max = max(group_ns)
    desc_buf = bytearray()
    desc_buf += DESC_MAGIC
    desc_buf += struct.pack("<HBHH", DESC_VERSION, n_max, queries, len(group_ns))
    desc_buf += bytes(group_ns)

    # GKR batch descriptors (with deterministic view_ref deduplication per batch)
    desc_buf += struct.pack("<H", len(gkr_batches))
    gkr_batch_views = []
    for (glay, blks), aux_v in zip(gkr_batches, gkr_aux_vecs):
        # Collect unique View atoms across all blocks of this batch in deterministic order
        v_list = []
        v_map = {}
        for blk in blks:
            for ce in blk.cols:
                for a in Z._view_atoms(ce):
                    if a.kid not in v_map:
                        v_map[a.kid] = len(v_list)
                        v_list.append(a)
            if blk.num_ex is not None:
                for a in Z._view_atoms(blk.num_ex):
                    if a.kid not in v_map:
                        v_map[a.kid] = len(v_list)
                        v_list.append(a)
        gkr_batch_views.append((v_list, v_map))
        desc_buf += struct.pack("<BH", glay.s, glay.m_mask)
        desc_buf += _enc_place(placements[aux_v.id])
        desc_buf += struct.pack("<I", len(v_list))
        for a in v_list:
            desc_buf += _enc_view_ref(a, placements[a.vec.id])
        desc_buf += struct.pack("<I", len(blks))
        for blk in blks:
            desc_buf += struct.pack("<IBQB", blk.offset, blk.nbits, blk.tid, len(blk.cols))
            for ce in blk.cols:
                desc_buf += _enc_ex_ast(ce, v_map)
            if blk.num_ex is None:
                desc_buf += struct.pack("<B", 0)
            else:
                desc_buf += struct.pack("<B", 1) + _enc_ex_ast(blk.num_ex, v_map)

    # Sumcheck descriptors (per cube size nv)
    desc_buf += struct.pack("<H", len(sizes))
    sc_views_per_nv = []
    sc_constraints_per_nv = []
    for nv in sizes:
        D = degs[nv]
        # Build list of individual constraints in exact `Z._instance_terms` order:
        #   first zerochecks `cir.zeros.get(nv, [])` multiplied by EqZC(0..nv-1), then sumzeros `cir.sums.get(nv, [])`!
        c_list = []
        eq_all = Z.Ex.atom(Z.EqZC(list(range(nv))))
        for ex, _tag in cir.zeros.get(nv, ()):
            c_list.append(eq_all * ex)
        for ex, eq_vars, _tag in cir.sums.get(nv, ()):
            if eq_vars:
                c_list.append(Z.Ex.atom(Z.EqZC(list(eq_vars))) * ex)
            else:
                c_list.append(ex)
        sc_constraints_per_nv.append(c_list)

        # Deterministic View atom order across constraints (matching `Z._view_atoms` sorted by repr(key))
        seen = {}
        for cex in c_list:
            for a in Z._view_atoms(cex):
                seen[a.kid] = a
        v_list = sorted(seen.values(), key=lambda a: repr(a.key))
        v_map = {a.kid: i for i, a in enumerate(v_list)}
        sc_views_per_nv.append((v_list, v_map))

        desc_buf += struct.pack("<BBI", nv, D, len(c_list))
        desc_buf += _enc_place(placements[sc_masks[nv].id])
        desc_buf += struct.pack("<I", len(v_list))
        for a in v_list:
            desc_buf += _enc_view_ref(a, placements[a.vec.id])
        lin_cache: dict = {}
        for cex in c_list:
            desc_buf += _enc_ex_ast(cex, v_map, lin_cache)

    raw_desc = bytes(desc_buf)
    c_root = circuit_desc_root(raw_desc)
    s_dig = stmt_digest(stmt_bytes)

    # 6. Start normative `Fpn2Transcript` matching `core/src/relation2.rs` byte for byte!
    hdr = header(llm_profile_id(profile))
    tr = Fpn2Transcript(LABEL_V2)
    tr.absorb_bytes(hdr)
    tr.absorb_bytes(c_root)
    tr.absorb_bytes(s_dig)
    for grp in groups:
        tr.absorb_bytes(grp.root)

    body = bytearray()
    body += c_root
    body += s_dig
    for grp in groups:
        body += grp.root

    claims = {gi: Z._Claims() for gi in range(len(groups))}
    sc_B = CPU
    if engine is not None and hasattr(engine, "cp"):
        from . import field_gpu as FG
        sc_B = FG.GpuBackend

    # ---- GKR batches
    if gkr_batches:
        gamma_lu = tr.squeeze_fp3()
        beta_lu = tr.squeeze_fp3()
        for (glay, blks), (lc, ma, md), aux_v, (v_list, _v_map) in zip(
            gkr_batches, gkr_batch_masks, gkr_aux_vecs, gkr_batch_views
        ):
            leaves = FE._build_gkr_leaves_direct(glay, blks, gamma_lu, beta_lu, ma, md, B=sc_B, engine=engine)
            gkr_res = FE._prove_gkr_on_packed_leaves(glay, leaves, tr, libra_coeffs=lc, mask_a=ma, mask_d=md,
                                                     engine=engine)
            del leaves
            body += gkr_res.proof
            r_gkr = gkr_res.r_gkr

            gc_vals = []
            for a in v_list:
                spec = ("sh", a.vec.id, tuple(a.local_point(r_gkr)), a.shift) if a.shift else ("pt", a.vec.id, tuple(a.local_point(r_gkr)))
                pl = placements[a.vec.id]
                val = FE._eval_vec_claim_prover(groups[pl.group_idx].cells, pl, spec)
                claims[pl.group_idx].add(spec, val)
                gc_vals.append(val)

            left_idx, right_idx = glay.mask_leaf_indices
            n_l, m_m = glay.libra_coeff_count, glay.m_mask
            last = m_m - 1
            a_entries, d_entries = [], []
            for m in range(m_m):
                el, er = ONE, ONE
                il, ir = left_idx[m], right_idx[m]
                for bit in range(glay.s):
                    rb = r_gkr[bit]
                    el = hmul(el, rb if (il >> bit) & 1 else hsub(ONE, rb))
                    er = hmul(er, rb if (ir >> bit) & 1 else hsub(ONE, rb))
                if m < last:
                    a_entries.append((n_l + m, hsub(el, er)))
                    d_entries.append((n_l + m_m + m, hadd(el, er)))
                else:
                    d_entries.append((n_l + m_m + m, el))
                    d_entries.append((n_l + m, er))
            aux_pl = placements[aux_v.id]
            val_a = FE._eval_vec_claim_prover(groups[aux_pl.group_idx].cells, aux_pl, ("linear_idx", aux_v.id, tuple(a_entries)))
            val_d = FE._eval_vec_claim_prover(groups[aux_pl.group_idx].cells, aux_pl, ("linear_idx", aux_v.id, tuple(d_entries)))
            claims[aux_pl.group_idx].add(("linear_idx", aux_v.id, tuple(a_entries)), val_a)
            claims[aux_pl.group_idx].add(("linear_idx", aux_v.id, tuple(d_entries)), val_d)
            gc_vals.extend([val_a, val_d])

            for k, (r_k, g_r) in enumerate(zip(gkr_res.layer_points, gkr_res.layer_libra_evals), start=1):
                off_l = glay.layer_libra_offset(k)
                entries_k = []
                for i, ri in enumerate(r_k):
                    r2 = hmul(ri, ri)
                    r3 = hmul(r2, ri)
                    for j, pw in enumerate((ONE, ri, r2, r3)):
                        entries_k.append((off_l + 4 * i + j, pw))
                claims[aux_pl.group_idx].add(("linear_idx", aux_v.id, tuple(entries_k)), g_r)

            gc_raw = enc3s(gc_vals)
            body += gc_raw
            tr.absorb_bytes(gc_raw)

    # ---- Sumchecks
    vcache = {}
    for nv, (v_list, _v_map), c_list in zip(sizes, sc_views_per_nv, sc_constraints_per_nv):
        D = degs[nv]
        r_zc = [tr.squeeze_fp3() for _ in range(nv)]
        lambdas = [tr.squeeze_fp3() for _ in range(len(c_list))]
        total = Z._instance_terms(cir, nv, r_zc, lambdas)
        mv = sc_masks[nv]
        cnt = nv * (D + 1)
        coef = Z._mask_coef(mv, cnt)
        G_sum = Z._mask_sum(coef, nv, D)
        G_bytes = enc3(G_sum)
        body += G_bytes
        tr.absorb_bytes(struct.pack("<I", nv) + G_bytes)
        rho = tr.squeeze_fp3()

        tables = Z._materialize(sc_B, total, nv, vcache)
        msgs_raw, r = FE._sumcheck_prove_fpn2(sc_B, total, nv, D, tables, coef, rho, tr)
        del tables
        body += msgs_raw

        cvals = []
        for a in v_list:
            spec = ("sh", a.vec.id, tuple(a.local_point(r)), a.shift) if a.shift else ("pt", a.vec.id, tuple(a.local_point(r)))
            pl = placements[a.vec.id]
            val = FE._eval_vec_claim_prover(groups[pl.group_idx].cells, pl, spec)
            cvals.append(val)
            claims[pl.group_idx].add(spec, val)
        gval = ZERO
        for i in range(nv):
            gval = hadd(gval, Z._gi(coef, i, D, r[i]))
        mv_pl = placements[mv.id]
        claims[mv_pl.group_idx].add(("pw", mv.id, tuple(r), D), gval)

        cb = enc3s(cvals) + enc3(gval)
        body += cb
        tr.absorb_bytes(cb)
    vcache.clear()

    # ---- Batched multi-size Coset-4 Basefold opening
    pcs_lay = MP.MultiPcsLayout(n=n_max, n_groups=len(groups), queries=queries, group_ns=tuple(group_ns))
    weights = []
    group_claims = []
    for gi in range(len(groups)):
        cl = claims[gi]
        ng = group_ns[gi]
        tr.absorb_bytes(struct.pack("<I", len(cl.items)))
        mus = [tr.squeeze_fp3() for _ in range(len(cl.items))]
        W_g = np.zeros((1 << ng, 3), dtype=np.uint64)
        y_g = ZERO
        for spec, val, mu in zip(cl.items, cl.vals, mus):
            pl = placements[spec[1]]
            lw = FE._claim_weight_table(spec, pl.nbits)
            scaled = MP._fp3_mul_scalar_host(lw, mu)
            sz = 1 << pl.nbits
            W_g[pl.offset:pl.offset + sz] = MP._fp3_add_dev(None, W_g[pl.offset:pl.offset + sz], scaled)
            y_g = hadd(y_g, hmul(mu, val))
        weights.append(W_g)
        group_claims.append(y_g)

    pcs_pf = MP.prove_multi_open(pcs_lay, groups, weights, group_claims, tr, engine=engine, rng=rng)
    body += pcs_pf

    # 7. Exact fixed-size zero-padded FPN2 container (`C_p` bytes!)
    c_p = int(profile["c_p"])
    used = len(body)
    total_len = len(hdr) + used
    if total_len > c_p:
        raise ValueError(f"Relation 2 body {total_len} B exceeds profile C_p = {c_p} B")
    container = bytes(hdr) + bytes(body) + bytes(c_p - total_len)
    assert len(container) == c_p
    return Relation2Artifacts(
        container=container,
        desc=raw_desc,
        circuit_root=c_root,
        stmt_digest=s_dig,
        body_used=used,
        profile_name=profile["name"],
    )


_INTERN_LOCK = threading.Lock()


def ensure_threadsafe_dsl_interning():
    """Make `dsl._intern` (global atom-key -> kid table) safe for lock-step prover threads that build their
    circuits concurrently. Behavior-preserving: same table, same ids; only the check-then-insert is locked."""
    if getattr(Z, "_fpn_threadsafe_intern", False):
        return
    table = Z._KID

    def _intern(key):
        k = table.get(key)
        if k is None:
            with _INTERN_LOCK:
                k = table.get(key)
                if k is None:
                    k = table[key] = len(table)
        return k

    Z._intern = _intern
    Z._fpn_threadsafe_intern = True


_CCB_LOCK = threading.Lock()
_CCB_STATE = {"depth": 0, "saved": None}


@contextmanager
def _claim_chunk_bits(bits: int):
    """Thread-safe scoped override of `dsl.CLAIM_CHUNK_BITS` (lock-step batch provers share the module)."""
    with _CCB_LOCK:
        if _CCB_STATE["depth"] == 0:
            _CCB_STATE["saved"] = Z.CLAIM_CHUNK_BITS
            Z.CLAIM_CHUNK_BITS = bits
        _CCB_STATE["depth"] += 1
    try:
        yield
    finally:
        with _CCB_LOCK:
            _CCB_STATE["depth"] -= 1
            if _CCB_STATE["depth"] == 0:
                Z.CLAIM_CHUNK_BITS = _CCB_STATE["saved"]


@dataclass
class _StaticDescriptor:
    """Scoped cache for the envelope-only LLM v3 circuit builder."""

    layout: tuple | None = None
    encoded: tuple[bytes, bytes] | None = None


_static_descriptor = ContextVar("_static_descriptor", default=None)


# ----------------------------------------------------------------------------- compiled static spec (K1-M3 desc cache)
STRUCT_KEY_VERSION = b"FPN2-R2SPEC-v1"


_ATOM_BYTES: dict = {}
_ATOM_BYTES_OWNER: list = [None]


def _atom_bytes(kid: int, atom) -> bytes:
    """Canonical bytes of an atom's interned key (memoised by kid; reset if `dsl._KID` is ever replaced)."""
    b = _ATOM_BYTES.get(kid)
    if b is None:
        b = _ATOM_BYTES[kid] = repr(atom.key).encode()
    return b


class _StructMemo:
    """Per-circuit memo of `relation2_structure_key` (attached to the circuit object, dies with it).

    `lins`: id -> (Lin, canonical row).  `dsl.Lin` / atoms are immutable value objects (dsl itself caches and
    interns their keys), so a row is reused for the same Lin object.  `exs`: id -> (Ex, snapshot of `ex.terms`,
    16-byte digest).  `Ex.terms` is a mutable list, so a memoised digest is reused ONLY when the current list
    still equals the snapshot (element-wise, identity fast path in C); any in-place edit recomputes it."""

    __slots__ = ("lins", "exs", "used")

    def __init__(self):
        self.lins: dict = {}
        self.exs: dict = {}
        self.used = 0

    def lin_row(self, l):
        m = self.lins.get(id(l))
        if m is not None and m[0] is l:
            return m[1]
        row = (tuple((_atom_bytes(kid, a), c) for kid, (a, c) in sorted(l.items.items(), key=lambda t: t[0])),
               l.const)
        self.lins[id(l)] = (l, row)
        return row

    def ex(self, ex) -> bytes | None:
        if ex is None:
            return None
        if isinstance(ex, Z.Lin):
            return b"L" + self._digest([(ONE, ((ex, 1),))])
        if not isinstance(ex, Z.Ex):
            raise TypeError(f"unsupported expression in Relation 2 structure: {type(ex).__name__}")
        self.used += 1
        terms = ex.terms
        m = self.exs.get(id(ex))
        if m is not None and m[0] is ex and m[1] == terms:
            return m[2]
        d = self._digest(terms)
        self.exs[id(ex)] = (ex, list(terms), d)
        return d

    def _digest(self, terms) -> bytes:
        row = self.lin_row
        body = tuple((c, tuple((row(l), int(p)) for l, p in f)) for c, f in terms)
        try:
            blob = marshal.dumps(body, 2)          # version 2: no object refs -> canonical bytes for equal values
        except ValueError:                         # a non-marshallable scalar (e.g. numpy int coefficient)
            blob = repr(body).encode()
        return hashlib.blake2b(blob, digest_size=16, person=b"FPN2-R2SPEC-EX\x00\x00").digest()


def _struct_memo(cir) -> _StructMemo:
    if _ATOM_BYTES_OWNER[0] is not Z._KID:     # kid -> key table replaced: kids may now name other atoms
        _ATOM_BYTES.clear()
        _ATOM_BYTES_OWNER[0] = Z._KID
    memo = getattr(cir, "_fpn_r2_struct_memo", None)
    if not isinstance(memo, _StructMemo):
        memo = _StructMemo()
        try:
            cir._fpn_r2_struct_memo = memo
        except AttributeError:
            pass
    return memo


def relation2_structure_key(
    cir,
    phase_plan,
    *,
    n_public_vals: int,
    n_public_seqs: int,
    profile: dict,
    queries: int,
    gkr_masks: int,
    gkr_max_s: int,
    n_group: int | None,
) -> bytes:
    """32-byte structural fingerprint of the static compile input of `prove_relation2_multiphase`.

    Covers every vector's static metadata (id, name, nbits, content, phase, ext, tail), the phase plan
    `(phase_id, n_challenges)`, every zerocheck / sumzero expression (term coefficients, factor powers, each
    linear form's atoms and coefficients; atoms by their full interned key: vector id, varmap, fixed bits, shift,
    challenge / public indices, `SelLt.n`, `IndexP.scale`) with its eq-vars, every lookup (table columns, mult
    vector, blind_double, each part's columns and selector), the public input arity, the profile id and the
    packing / GKR / query parameters.  Witness values, tags and fill functions are not part of it.

    Any change to any of these changes the key (BLAKE2b over the complete canonical structure, never a sample),
    so a cached `CompiledRelation2Spec` is only reused for a circuit that compiles to the same bytes.  Per-Ex
    digests are memoised on the circuit and re-validated against the current `Ex.terms` on every call, so a
    re-proved circuit costs one C-level list compare per constraint instead of a full re-walk."""
    import gc

    memo = _struct_memo(cir)
    gc_on = gc.isenabled()
    if gc_on:
        gc.disable()                            # the walk allocates many small tuples: no gen-2 sweeps mid-walk
    try:
        memo.used = 0
        ex = memo.ex
        vecs = tuple((int(v.id), str(v.name).encode(), int(v.nbits), int(v.content), int(v.phase), bool(v.is_ext),
                      int(v.tail)) for v in cir.vecs)
        phases = tuple((int(pid), int(n_ch)) for pid, n_ch, _fn in phase_plan)
        zeros = tuple((int(nv), tuple([ex(e) for e, _tag in cir.zeros[nv]])) for nv in sorted(cir.zeros))
        sums = tuple((int(nv), tuple([(ex(e), tuple(int(x) for x in eq)) for e, eq, _tag in cir.sums[nv]]))
                     for nv in sorted(cir.sums))
        lookups = []
        for name in sorted(cir.lookups):
            lk = cir.lookups[name]
            tbl = None
            if lk.table is not None:
                nvt, tcols = lk.table
                tbl = (int(nvt), tuple(ex(c) for c in tcols))
            parts = tuple((int(nvp), tuple(ex(c) for c in cols), ex(sel)) for nvp, cols, sel, _v, _sv in lk.parts)
            mult = None if lk.mult is None else int(lk.mult.id)
            lookups.append((str(name).encode(), tbl, mult, bool(getattr(lk, "blind_double", False)), parts))
        params = (STRUCT_KEY_VERSION, DESC_VERSION_V2, int(n_public_vals), int(n_public_seqs), llm_profile_id(profile),
                  str(profile.get("name")).encode(), int(queries), int(gkr_masks), int(gkr_max_s),
                  None if n_group is None else int(n_group))
        blob = marshal.dumps((params, vecs, phases, zeros, sums, tuple(lookups)), 2)
        if len(memo.exs) > 2 * memo.used + 4096:    # edited circuits: drop digests of Ex objects no longer present
            memo.exs.clear()
            memo.lins.clear()
    finally:
        if gc_on:
            gc.enable()
    return hashlib.blake2b(blob, digest_size=32, person=b"FPN2-R2SPECKEY\x00\x00").digest()


@dataclass(eq=False)
class CompiledRelation2Spec:
    """Reusable compiled static half of `prove_relation2_multiphase`: canonical `CircuitDesc` bytes, their
    `circuit_root`, and the structural key of the circuit they were compiled from (plus the engine plans
    compiled for it, attached lazily by `k1_bridge`).  Pass it as `compiled_spec=` (or to
    `k1_bridge.prove_relation2_batch_k1`); every use re-derives the structure key of the presented circuit and
    refuses a mismatch, and `stmt_digest` / public inputs are always recomputed per proof."""

    desc: bytes
    circuit_root: bytes
    structure_key: bytes
    profile_name: str
    queries: int
    n_group: int | None
    gkr_masks: int
    gkr_max_s: int
    n_public_vals: int
    n_public_seqs: int
    data_vec_count: int
    engine_plans: dict = field(default_factory=dict, repr=False)

    def key_for(self, cir, phase_plan, *, n_public_vals, n_public_seqs, profile) -> bytes:
        return relation2_structure_key(
            cir, phase_plan, n_public_vals=n_public_vals, n_public_seqs=n_public_seqs, profile=profile,
            queries=self.queries, gkr_masks=self.gkr_masks, gkr_max_s=self.gkr_max_s, n_group=self.n_group)

    def check(self, cir, phase_plan, *, public_vals=(), public_seqs=(), profile: dict = LLM_STD_V1) -> bytes:
        """Raise `ValueError` unless `cir` (with this phase plan / public arity / profile) compiles to `desc`."""
        if profile.get("name") != self.profile_name:
            raise ValueError(f"compiled_spec is for profile {self.profile_name!r}, not {profile.get('name')!r}")
        key = self.key_for(cir, phase_plan, n_public_vals=len(public_vals), n_public_seqs=len(public_seqs),
                           profile=profile)
        if key != self.structure_key:
            raise ValueError("compiled_spec does not match this circuit's structure (vectors / constraints / lookups / "
                             "phase plan / public arity / profile / parameters changed): recompile it")
        return key


_SPECS: OrderedDict = OrderedDict()
_SPECS_LOCK = threading.Lock()
SPEC_STATS = {"hits": 0, "misses": 0, "explicit": 0}
SPEC_CACHE_SIZE = 8


def clear_spec_cache():
    with _SPECS_LOCK:
        _SPECS.clear()
        for k in SPEC_STATS:
            SPEC_STATS[k] = 0


def _spec_cache_get(key: bytes):
    with _SPECS_LOCK:
        spec = _SPECS.get(key)
        if spec is not None:
            _SPECS.move_to_end(key)
        return spec


def _spec_cache_put(spec: CompiledRelation2Spec):
    with _SPECS_LOCK:
        _SPECS[spec.structure_key] = spec
        _SPECS.move_to_end(spec.structure_key)
        while len(_SPECS) > SPEC_CACHE_SIZE:
            _SPECS.popitem(last=False)


def compile_relation2_spec(
    cir,
    phase_plan,
    *,
    public_vals=(),
    public_seqs=(),
    profile: dict = LLM_STD_V1,
    queries: int = 128,
    gkr_masks: int = 8,
    gkr_max_s: int = 26,
    n_group: int | None = None,
    _allow_weak_queries_for_test: bool = False,
) -> CompiledRelation2Spec:
    """Compile the static `CircuitDesc` of `cir` once into a reusable `CompiledRelation2Spec` (the circuit is left
    exactly as it was: the structural mask vectors the compiler allocates are removed again).  Only the arity of
    `public_vals` / `public_seqs` matters here."""
    n0 = len(cir.vecs)
    key = relation2_structure_key(cir, phase_plan, n_public_vals=len(public_vals), n_public_seqs=len(public_seqs),
                                  profile=profile, queries=queries, gkr_masks=gkr_masks, gkr_max_s=gkr_max_s,
                                  n_group=n_group)
    try:
        art = prove_relation2_multiphase(
            cir, phase_plan, {}, b"", public_vals=public_vals, public_seqs=public_seqs, profile=profile,
            queries=queries, gkr_masks=gkr_masks, gkr_max_s=gkr_max_s, n_group=n_group,
            _allow_weak_queries_for_test=_allow_weak_queries_for_test, _desc_only=True)
    finally:
        del cir.vecs[n0:]
    spec = CompiledRelation2Spec(
        desc=art.desc, circuit_root=art.circuit_root, structure_key=key, profile_name=profile["name"],
        queries=int(queries), n_group=n_group, gkr_masks=int(gkr_masks), gkr_max_s=int(gkr_max_s),
        n_public_vals=len(public_vals), n_public_seqs=len(public_seqs), data_vec_count=n0)
    _spec_cache_put(spec)
    return spec


def prove_relation2_multiphase(
    cir,
    phase_plan: list[tuple[int, int, object]],
    challenge_atoms: dict[tuple[int, int], ChallengeAtom],
    stmt_bytes: bytes,
    *,
    public_vals: list[int] | tuple[int, ...] = (),
    public_seqs: list[list[int]] | tuple[tuple[int, ...], ...] = (),
    public_horner_atoms: list[PublicHornerAtom] | tuple[PublicHornerAtom, ...] = (),
    profile: dict = LLM_STD_V1,
    engine=None,
    queries: int = 128,
    gkr_masks: int = 8,
    gkr_max_s: int = 26,
    n_group: int | None = None,
    rng=None,
    _allow_weak_queries_for_test: bool = False,
    _desc_only: bool = False,
    use_k1: bool | None = None,
    compiled_spec: CompiledRelation2Spec | None = None,
    _allow_k1_under_force: bool = False,
) -> Relation2Artifacts:
    """Compile and prove a Multi-Phase Declarative `CircuitDesc` v2 (`DESC_VERSION_V2 = 2`) into a fixed-size
    `8 MiB` `FPN2` Relation 2 container verifiable directly by zero-dependency Rust `fpn-verify`.

    Parameters
    ----------
    cir : dsl.Circuit
        Circuit whose vectors are tagged with `v.phase` matching `phase_id` in `phase_plan`, and whose
        constraints/lookups use `ChallengeAtom(phase_idx, ch_idx)` for interactive challenges.
    phase_plan : list[(phase_id, n_challenges, fill_fn)]
        Ordered commit-then-squeeze phases before the final Mask phase:
          * `phase_id` (int): matches `v.phase` of vectors committed in this phase;
          * `n_challenges` (int): number of `Fp3` challenges squeezed immediately after committing this phase;
          * `fill_fn` (None | callable(cir, phase_challenges)): invoked right before committing this phase
            to populate `cir.set(v, ...)` for this phase's vectors using earlier squeezed challenges.
    challenge_atoms : dict[(phase_idx, ch_idx) -> ChallengeAtom]
        Symbolic atoms whose `.value` will be bound in-place as each phase squeezes its challenges.
    use_k1 : None | bool
        Public releases use the Python prover. With the optional `k1_bridge` installed,
        `None` (default) = use the production `fpn_k1` build when one is
        found and the call is a plain production proof (no `rng`, no `dsl.FORCE`, no lock-step batch, known
        profile), else the Python prover; `True` = require it (raises `k1_bridge.K1Unavailable`, or `RuntimeError`
        when the optional bridge is not included in this build); `False` = Python.
        Same `CircuitDesc`, same container format; ignored for `_desc_only`.
    compiled_spec : None | CompiledRelation2Spec
        A spec from `compile_relation2_spec` for this circuit structure.  The structure key of `cir` is re-derived
        and must match (else `ValueError`); on the engine path the whole static compile is then skipped.  Without
        it, engine-path calls look the structure key up in an in-process LRU of specs (`relation2_structure_key`
        changes with any structural edit, so a stale spec is never reused).  The Python prover always compiles
        and checks its `CircuitDesc` against the spec.
    """
    if profile["security_tier"] == 1 and queries < MIN_STANDARD_QUERIES_V2 and not _allow_weak_queries_for_test:
        raise ValueError(f"STANDARD v2 profile requires unique-decoding queries >= {MIN_STANDARD_QUERIES_V2}, got {queries}")
    k1_route = None
    k1_bridge = None
    if not _desc_only and use_k1 is not False:
        try:
            from . import k1_bridge as _k1_bridge
            k1_bridge = _k1_bridge
        except ImportError:
            if use_k1 is True:
                raise RuntimeError("fpn_k1 bridge is not included in this build")
        if k1_bridge is not None:
            k1_route = k1_bridge.select(
                use_k1, engine=engine, rng=rng, profile=profile, allow_force=_allow_k1_under_force,
            )
    n_group_arg = n_group

    # 0. Compiled static spec: explicit handle (always structure-checked) or structural-key cache (engine path).
    spec = None
    struct_key = None
    t_spec = time.perf_counter()
    if compiled_spec is not None and not _desc_only:
        want = (compiled_spec.queries, compiled_spec.gkr_masks, compiled_spec.gkr_max_s, compiled_spec.n_group)
        if want != (int(queries), int(gkr_masks), int(gkr_max_s), n_group):
            raise ValueError(f"compiled_spec was compiled for (queries, gkr_masks, gkr_max_s, n_group) = {want}")
        struct_key = compiled_spec.check(cir, phase_plan, public_vals=public_vals, public_seqs=public_seqs,
                                         profile=profile)
        spec = compiled_spec
        SPEC_STATS["explicit"] += 1
    elif k1_route is not None:
        struct_key = relation2_structure_key(
            cir, phase_plan, n_public_vals=len(public_vals), n_public_seqs=len(public_seqs), profile=profile,
            queries=queries, gkr_masks=gkr_masks, gkr_max_s=gkr_max_s, n_group=n_group)
        spec = _spec_cache_get(struct_key)
        SPEC_STATS["hits" if spec is not None else "misses"] += 1
    spec_s = time.perf_counter() - t_spec
    if k1_route is not None and spec is not None:
        art = k1_bridge.prove(
            k1_route, spec=spec, cir=cir, phase_plan=phase_plan, challenge_atoms=challenge_atoms,
            public_seqs=public_seqs, public_horner_atoms=public_horner_atoms, stmt_bytes=stmt_bytes,
            raw_pub=encode_public_inputs(public_vals, public_seqs), s_dig=stmt_digest(stmt_bytes), profile=profile,
            artifacts_cls=Relation2Artifacts, static={"r2.spec_hit": True, "r2.spec_s": spec_s},
        )
        if art is not None:
            return art

    # 1. Deterministic group packing plan across ALL phases BEFORE starting transcript (static circuit_root!)
    all_data_vecs = [v for pid, _, _ in phase_plan for v in cir.vecs if v.phase == pid]
    if n_group is None:
        n_group = FE.choose_group_nbits(all_data_vecs, queries=queries, min_n=10)

    phase_lists = []
    phase_ns = []
    placements: dict[int, FE.VecPlacement] = {}
    group_ns: list[int] = []
    phase_meta: list[tuple[int, int]] = []  # (n_phase_groups, n_challenges)

    for pid, n_ch, _fn in phase_plan:
        p_vecs = [v for v in cir.vecs if v.phase == pid]
        p_lists, p_pl, p_ns = FE.pack_phase_adaptive(p_vecs, n_group, queries, start_group_idx=len(group_ns))
        placements.update(p_pl)
        phase_lists.append(p_lists)
        phase_ns.append(p_ns)
        group_ns.extend(p_ns)
        phase_meta.append((len(p_ns), int(n_ch)))

    # Plan GKR batches & Sumchecks structurally (static, witness-independent!)
    gkr_batches = FE.plan_unified_gkr_batches(cir, m_mask=gkr_masks, max_s=gkr_max_s)
    for _glay, blks in gkr_batches:
        for blk in blks:
            if not blk.is_linear_num:
                raise ValueError(f"Relation 2 v2 requires linear lookup numerators (got {blk.name})")

    sizes = sorted(set(cir.zeros) | set(cir.sums))
    degs = {nv: Z._degree(cir, nv) for nv in sizes}

    # Allocate Mask phase vectors structurally (committed in the final phase with n_challenges = 0)
    n_data_vecs = len(cir.vecs)
    gkr_aux_vecs = []
    sc_masks = {}
    mask_vecs = []
    for bi, (glay, _blks) in enumerate(gkr_batches):
        n_aux = glay.libra_coeff_count + 2 * glay.m_mask
        aux_nb = max(1, (n_aux - 1).bit_length())
        aux_v = cir.vec(f"mask:gkr_aux:{bi}", aux_nb, n_aux, phase=20, tail=0)
        aux_v.is_ext = True
        gkr_aux_vecs.append(aux_v)
        mask_vecs.append(aux_v)
    for nv in sizes:
        D = degs[nv]
        cnt = nv * (D + 1)
        nb = max(1, (cnt - 1).bit_length())
        mv = cir.vec(f"mask:sc:{nv}", nb, cnt, phase=20, tail=0)
        mv.is_ext = True
        sc_masks[nv] = mv
        mask_vecs.append(mv)

    mask_lists, mask_pl, mask_ns = FE.pack_phase_adaptive(mask_vecs, n_group, queries, start_group_idx=len(group_ns))
    placements.update(mask_pl)
    group_ns.extend(mask_ns)
    if mask_ns:
        phase_meta.append((len(mask_ns), 0))

    # 2. Encode static canonical `CircuitDesc` v2 BEFORE committing any witness!
    n_max = max(group_ns)
    cache = None if _desc_only else _static_descriptor.get()
    layout = (tuple(group_ns), tuple(phase_meta), queries, len(public_vals), len(public_seqs),
              tuple((nv, degs[nv]) for nv in sizes))
    if cache is not None and cache.encoded is not None and cache.layout is not None and cache.layout != layout:
        raise ValueError("Static circuit layout changed within the batch")
    encode = cache is None or cache.encoded is None
    desc_buf = bytearray()
    if encode:
        desc_buf += DESC_MAGIC
        desc_buf += struct.pack("<HBHH", DESC_VERSION_V2, n_max, queries, len(group_ns))
        desc_buf += bytes(group_ns)
        desc_buf += struct.pack("<B", len(phase_meta))
        for ng_p, nch_p in phase_meta:
            desc_buf += struct.pack("<HH", ng_p, nch_p)
        desc_buf += struct.pack("<HH", len(public_vals), len(public_seqs))

        desc_buf += struct.pack("<H", len(gkr_batches))
    gkr_batch_views = []
    for (glay, blks), aux_v in zip(gkr_batches, gkr_aux_vecs):
        v_list, v_map = [], {}
        for blk in blks:
            for ce in blk.cols:
                for a in Z._view_atoms(ce):
                    if a.kid not in v_map:
                        v_map[a.kid] = len(v_list)
                        v_list.append(a)
            if blk.num_ex is not None:
                for a in Z._view_atoms(blk.num_ex):
                    if a.kid not in v_map:
                        v_map[a.kid] = len(v_list)
                        v_list.append(a)
        gkr_batch_views.append((v_list, v_map))
        if encode:
            desc_buf += struct.pack("<BH", glay.s, glay.m_mask)
            desc_buf += _enc_place(placements[aux_v.id])
            desc_buf += struct.pack("<I", len(v_list))
            for a in v_list:
                desc_buf += _enc_view_ref(a, placements[a.vec.id])
            desc_buf += struct.pack("<I", len(blks))
            for blk in blks:
                desc_buf += struct.pack("<IBQB", blk.offset, blk.nbits, blk.tid, len(blk.cols))
                for ce in blk.cols:
                    desc_buf += _enc_ex_ast(ce, v_map)
                if blk.num_ex is None:
                    desc_buf += struct.pack("<B", 0)
                else:
                    desc_buf += struct.pack("<B", 1) + _enc_ex_ast(blk.num_ex, v_map)

    if encode:
        desc_buf += struct.pack("<H", len(sizes))
    sc_views_per_nv = []
    sc_constraints_per_nv = []
    for nv in sizes:
        D = degs[nv]
        c_list = []
        eq_all = Z.Ex.atom(Z.EqZC(list(range(nv))))
        for ex, _tag in cir.zeros.get(nv, ()):
            c_list.append(eq_all * ex)
        for ex, eq_vars, _tag in cir.sums.get(nv, ()):
            c_list.append(Z.Ex.atom(Z.EqZC(list(eq_vars))) * ex if eq_vars else ex)
        sc_constraints_per_nv.append(c_list)

        seen = {}
        for cex in c_list:
            for a in Z._view_atoms(cex):
                seen[a.kid] = a
        v_list = sorted(seen.values(), key=lambda a: repr(a.key))
        v_map = {a.kid: i for i, a in enumerate(v_list)}
        sc_views_per_nv.append((v_list, v_map))

        if encode:
            desc_buf += struct.pack("<BBI", nv, D, len(c_list))
            desc_buf += _enc_place(placements[sc_masks[nv].id])
            desc_buf += struct.pack("<I", len(v_list))
            for a in v_list:
                desc_buf += _enc_view_ref(a, placements[a.vec.id])
            lin_cache: dict = {}
            for cex in c_list:
                desc_buf += _enc_ex_ast(cex, v_map, lin_cache)

    if encode:
        raw_desc = bytes(desc_buf)
        c_root = circuit_desc_root(raw_desc)
        if cache is not None:
            cache.layout = layout
            cache.encoded = raw_desc, c_root
    else:
        raw_desc, c_root = cache.encoded
        if cache.layout is None:
            cache.layout = layout
    if compiled_spec is not None and not _desc_only and (raw_desc != compiled_spec.desc or c_root != compiled_spec.circuit_root):
        raise ValueError("compiled_spec CircuitDesc differs from the circuit's compiled CircuitDesc")
    raw_pub = encode_public_inputs(public_vals, public_seqs)
    s_dig = stmt_digest(stmt_bytes)
    if _desc_only:
        return Relation2Artifacts(
            container=b"", desc=raw_desc, circuit_root=c_root, stmt_digest=s_dig,
            body_used=0, profile_name=profile["name"], public_inputs=raw_pub,
        )
    if k1_route is not None and spec is None:
        spec = CompiledRelation2Spec(
            desc=raw_desc, circuit_root=c_root, structure_key=struct_key, profile_name=profile["name"],
            queries=int(queries), n_group=n_group_arg, gkr_masks=int(gkr_masks), gkr_max_s=int(gkr_max_s),
            n_public_vals=len(public_vals), n_public_seqs=len(public_seqs), data_vec_count=n_data_vecs)
        if encode:                     # only a desc compiled HERE (not a session-scoped one) enters the cache
            _spec_cache_put(spec)
        art = k1_bridge.prove(
            k1_route, spec=spec, cir=cir, phase_plan=phase_plan, challenge_atoms=challenge_atoms,
            public_seqs=public_seqs, public_horner_atoms=public_horner_atoms, stmt_bytes=stmt_bytes,
            raw_pub=raw_pub, s_dig=s_dig, profile=profile, artifacts_cls=Relation2Artifacts,
            static={"r2.spec_hit": False, "r2.spec_s": spec_s},
        )
        if art is not None:
            del cir.vecs[n_data_vecs:]   # the engine draws its own masks: leave the circuit as found (next call hits)
            return art

    # 3. Start normative `Fpn2Transcript` matching Rust `core/src/relation2.rs` v2 byte-for-byte!
    hdr = header(llm_profile_id(profile))
    tr = Fpn2Transcript(LABEL_V2)
    tr.absorb_bytes(hdr)
    tr.absorb_bytes(c_root)
    tr.absorb_bytes(s_dig)
    if raw_pub:
        tr.absorb_bytes(raw_pub)

    # 4. Execute & commit each phase interactively, squeezing challenges in exact declarative order
    groups: list[MP.GroupCommitment] = []
    phase_challenges: list[list[tuple[int, int, int]]] = []
    deferred_acts = []
    from . import cuda_engine as CE
    _rdv = CE.active_rendezvous()
    _b_div = max(1, _rdv.width) if _rdv is not None else 1
    from ..runtime.budget import ResourceBudget, detect_host_ram_gib

    available = (_rdv.available_vram if _rdv is not None else CE.available_vram(engine))
    budget = ResourceBudget.for_device(available, detect_host_ram_gib())
    vpart = budget.prover_vram_partition(_b_div, available_vram_bytes=available or None)
    host_available = budget.host_ram_limit_bytes
    try:
        import psutil
        host_available = min(host_available, psutil.virtual_memory().available)
    except ImportError:
        pass
    host_cells_budget = budget.prover_host_cells_bytes(_b_div, available_host_bytes=host_available)
    gpu = engine is not None and hasattr(engine, "cp")
    vram_keep_budget = vpart["code_keep_bytes"] if gpu else 0
    stream_min_n = 20 if gpu else 30
    host_kept = vram_kept = 0

    def commit_group(items, ng):
        nonlocal host_kept, vram_kept
        cells_bytes = (1 << ng) * 24
        code_bytes = (8 << ng) * 40
        release = host_kept + cells_bytes > host_cells_budget
        evict = gpu and vram_kept + code_bytes > vram_keep_budget
        grp = FE._commit_packed_group(
            items, ng, queries=queries, engine=engine, rng=rng,
            release_host=release, activations=deferred_acts, retain_code=not evict,
        )
        if grp.cells is not None:
            host_kept += cells_bytes
        if not evict:
            vram_kept += code_bytes
        elif _rdv is None:
            MP._free_pool_if_solo(engine)
        return grp

    for p_idx, ((pid, n_ch, fill_fn), p_lists, p_ns) in enumerate(zip(phase_plan, phase_lists, phase_ns)):
        if fill_fn is not None or p_idx == 0:
            with CE.py_serial():
                if fill_fn is not None:
                    fill_fn(cir, phase_challenges)
                if p_idx == 0:
                    for name in sorted(cir.lookups):
                        lk = cir.lookups[name]
                        if not getattr(lk, "_fpn_mult_done", False):   # batch compile workers may precompute
                            Z._logup_mult(cir, lk, rng=rng)
        for g_items, ng in zip(p_lists, p_ns):
            grp = commit_group(g_items, ng)
            groups.append(grp)
            tr.absorb_bytes(grp.root)
        chs = [tr.squeeze_fp3() for _ in range(int(n_ch))]
        phase_challenges.append(chs)
        for ci, cval in enumerate(chs):
            atom = challenge_atoms.get((p_idx, ci))
            if atom is not None:
                atom.value = cval
        for ha in public_horner_atoms:
            if ha.phase == p_idx:
                r_ch = chs[ha.ch_idx]
                acc = ZERO
                for tok in public_seqs[ha.seq_idx]:
                    acc = hadd(hmul(acc, r_ch), hf(int(tok) % P))
                ha.value = acc

    # Populate & commit final Mask phase
    gkr_batch_masks = []
    for (glay, _blks), aux_v in zip(gkr_batches, gkr_aux_vecs):
        lc, ma, md = MG.sample_gkr_masks(glay, rng=rng)
        gkr_batch_masks.append((lc, ma, md))
        n_l, m_m = glay.libra_coeff_count, glay.m_mask
        aux_arr = np.zeros((1 << aux_v.nbits, 3), dtype=np.uint64)
        aux_arr[:n_l] = lc
        aux_arr[n_l:n_l + m_m] = ma
        aux_arr[n_l + m_m:n_l + 2 * m_m] = md
        aux_v.vals = np.ascontiguousarray(aux_arr.T, dtype=np.uint64)
    for nv in sizes:
        D = degs[nv]
        cnt = nv * (D + 1)
        mv = sc_masks[nv]
        arr = np.zeros((1 << mv.nbits, 3), dtype=np.uint64)
        arr[:cnt] = MP._os_rand_fp3(cnt, rng=rng)
        mv.vals = np.ascontiguousarray(arr.T, dtype=np.uint64)

    for g_items, ng in zip(mask_lists, mask_ns):
        grp = commit_group(g_items, ng)
        groups.append(grp)
        tr.absorb_bytes(grp.root)

    for act in deferred_acts:
        act()
    deferred_acts.clear()
    for grp in groups:
        if grp.cells is not None:
            grp.cells_fn = None

    body = bytearray()
    body += c_root
    body += s_dig
    for grp in groups:
        body += grp.root

    claims = {gi: Z._Claims() for gi in range(len(groups))}
    sc_B = CPU
    if engine is not None and hasattr(engine, "cp"):
        from . import field_gpu as FG
        sc_B = FG.GpuBackend

    # 5. GKR batches (share one ResourceBudget-bounded device `vcache` across GKR & Sumchecks!)
    vcache = {}
    _vc_lim = vpart["vcache_bytes"] if gpu else Z.VCACHE_BYTES
    with Z.vcache_budget(_vc_lim):
      if gkr_batches:
        gamma_lu = tr.squeeze_fp3()
        beta_lu = tr.squeeze_fp3()
        for (glay, blks), (lc, ma, md), aux_v, (v_list, _v_map) in zip(
            gkr_batches, gkr_batch_masks, gkr_aux_vecs, gkr_batch_views
        ):
            if BO.gkr_fused_available(sc_B, engine):
                gkr_res = BO.gkr_leaves_and_prove(glay, blks, gamma_lu, beta_lu, ma, md, sc_B, engine, vcache, tr, lc)
                leaves = None
            else:
                gkr_res = None
                leaves = BO.gkr_leaves(glay, blks, gamma_lu, beta_lu, ma, md, sc_B, engine, vcache)
            with CE.py_serial():
                leaf_bytes = int(glay.n_leaves) * 48
                gkr_tree_need = leaf_bytes * 3
                low_mark = vpart["gkr_headroom_bytes"]
                if (leaves is not None and _rdv is not None and _rdv.width >= 2 and hasattr(leaves, "get")
                        and (_rdv.width * leaf_bytes > vpart["gkr_spill_threshold_bytes"])):
                    leaves = leaves.get()
                    vcache.clear()
                if gpu and leaves is not None:
                    _gp = engine.cp.get_default_memory_pool()
                    _free_now = CE.available_vram(engine)
                    if _free_now < gkr_tree_need + low_mark:
                        vcache.clear()
                        _gp.free_all_blocks()
                        _free_now = CE.available_vram(engine)
                    if _free_now < gkr_tree_need + low_mark and _rdv is None:
                        # Reclaim resident Basefold codewords (re-encoded lazily in Step B) before GKR tree build
                        for _grp in sorted(groups, key=lambda g: g.n, reverse=True):
                            if _grp.code_dev is not None or _grp.levels_dev is not None:
                                _grp.release_device()
                                _gp.free_all_blocks()
                                _free_now = CE.available_vram(engine)
                                if _free_now >= gkr_tree_need + low_mark:
                                    break
            if gkr_res is None:
                gkr_res = FE._prove_gkr_on_packed_leaves(glay, leaves, tr, libra_coeffs=lc, mask_a=ma, mask_d=md,
                                                         engine=engine)
            del leaves
            MP._free_pool_if_solo(engine)
            body += gkr_res.proof
            r_gkr = gkr_res.r_gkr

            gc_vals = []
            if sc_B is not CPU:
                g_vals = BO.claim_values(sc_B, v_list, r_gkr, vcache)
                for a, val in zip(v_list, g_vals):
                    spec = ("sh", a.vec.id, tuple(a.local_point(r_gkr)), a.shift) if a.shift else ("pt", a.vec.id, tuple(a.local_point(r_gkr)))
                    pl = placements[a.vec.id]
                    val = tuple(int(x) for x in val)
                    claims[pl.group_idx].add(spec, val)
                    gc_vals.append(val)
            else:
                for a in v_list:
                    spec = ("sh", a.vec.id, tuple(a.local_point(r_gkr)), a.shift) if a.shift else ("pt", a.vec.id, tuple(a.local_point(r_gkr)))
                    pl = placements[a.vec.id]
                    val = FE._eval_vec_claim_prover(groups[pl.group_idx].get_cells(), pl, spec)
                    claims[pl.group_idx].add(spec, val)
                    gc_vals.append(val)

            left_idx, right_idx = glay.mask_leaf_indices
            n_l, m_m = glay.libra_coeff_count, glay.m_mask
            last = m_m - 1
            a_entries, d_entries = [], []
            for m in range(m_m):
                el, er = ONE, ONE
                il, ir = left_idx[m], right_idx[m]
                for bit in range(glay.s):
                    rb = r_gkr[bit]
                    el = hmul(el, rb if (il >> bit) & 1 else hsub(ONE, rb))
                    er = hmul(er, rb if (ir >> bit) & 1 else hsub(ONE, rb))
                if m < last:
                    a_entries.append((n_l + m, hsub(el, er)))
                    d_entries.append((n_l + m_m + m, hadd(el, er)))
                else:
                    d_entries.append((n_l + m_m + m, el))
                    d_entries.append((n_l + m, er))
            aux_pl = placements[aux_v.id]
            val_a = FE._eval_vec_claim_prover(groups[aux_pl.group_idx].get_cells(), aux_pl, ("linear_idx", aux_v.id, tuple(a_entries)))
            val_d = FE._eval_vec_claim_prover(groups[aux_pl.group_idx].get_cells(), aux_pl, ("linear_idx", aux_v.id, tuple(d_entries)))
            claims[aux_pl.group_idx].add(("linear_idx", aux_v.id, tuple(a_entries)), val_a)
            claims[aux_pl.group_idx].add(("linear_idx", aux_v.id, tuple(d_entries)), val_d)
            gc_vals.extend([val_a, val_d])

            for k, (r_k, g_r) in enumerate(zip(gkr_res.layer_points, gkr_res.layer_libra_evals), start=1):
                off_l = glay.layer_libra_offset(k)
                entries_k = []
                for i, ri in enumerate(r_k):
                    r2 = hmul(ri, ri)
                    r3 = hmul(r2, ri)
                    for j, pw in enumerate((ONE, ri, r2, r3)):
                        entries_k.append((off_l + 4 * i + j, pw))
                claims[aux_pl.group_idx].add(("linear_idx", aux_v.id, tuple(entries_k)), g_r)

            gc_raw = enc3s(gc_vals)
            body += gc_raw
            tr.absorb_bytes(gc_raw)
        if sc_B is not CPU:
            Z._free(sc_B)

    # 6. Sumchecks
    with Z.vcache_budget(_vc_lim):
      for nv, (v_list, _v_map), c_list in zip(sizes, sc_views_per_nv, sc_constraints_per_nv):
        D = degs[nv]
        r_zc = [tr.squeeze_fp3() for _ in range(nv)]
        lambdas = [tr.squeeze_fp3() for _ in range(len(c_list))]
        total = Z._instance_terms(cir, nv, r_zc, lambdas)
        mv = sc_masks[nv]
        cnt = nv * (D + 1)
        coef = Z._mask_coef(mv, cnt)
        G_sum = Z._mask_sum(coef, nv, D)
        G_bytes = enc3(G_sum)
        body += G_bytes
        tr.absorb_bytes(struct.pack("<I", nv) + G_bytes)
        rho = tr.squeeze_fp3()

        msgs_raw, r = BO.sumcheck_materialized(sc_B, total, nv, D, coef, rho, tr, vcache)
        body += msgs_raw

        if sc_B is not CPU:
            with _claim_chunk_bits(28):
                cvals = [tuple(int(x) for x in v) for v in BO.claim_values(sc_B, v_list, r, vcache)]
            for a, val in zip(v_list, cvals):
                spec = ("sh", a.vec.id, tuple(a.local_point(r)), a.shift) if a.shift else ("pt", a.vec.id, tuple(a.local_point(r)))
                pl = placements[a.vec.id]
                claims[pl.group_idx].add(spec, val)
        else:
            cvals = []
            w_cache_cpu: dict = {}
            for a in v_list:
                spec = ("sh", a.vec.id, tuple(a.local_point(r)), a.shift) if a.shift else ("pt", a.vec.id, tuple(a.local_point(r)))
                pl = placements[a.vec.id]
                ck = (spec[0], pl.nbits, spec[2], spec[3] if spec[0] == "sh" else 0)
                wt = w_cache_cpu.get(ck)
                if wt is None:
                    wt = np.ascontiguousarray(FE._claim_weight_table(spec, pl.nbits).T, dtype=np.uint64)
                    w_cache_cpu[ck] = wt
                sl = np.ascontiguousarray(groups[pl.group_idx].get_cells()[pl.offset:pl.offset + (1 << pl.nbits)].T, dtype=np.uint64)
                val = CPU.esum(CPU.emul(sl, wt))
                cvals.append(val)
                claims[pl.group_idx].add(spec, val)
            w_cache_cpu.clear()
        gval = ZERO
        for i in range(nv):
            gval = hadd(gval, Z._gi(coef, i, D, r[i]))
        mv_pl = placements[mv.id]
        claims[mv_pl.group_idx].add(("pw", mv.id, tuple(r), D), gval)

        cb = enc3s(cvals) + enc3(gval)
        body += cb
        tr.absorb_bytes(cb)
        if sc_B is not CPU and nv >= 20:
            Z._free(sc_B)
    vcache.clear()
    BO.release_shared_barrier()
    if sc_B is not CPU:
        Z._free(sc_B)
        if engine is not None and hasattr(engine, "cp"):
            _p = engine.cp.get_default_memory_pool()
            if _p.free_bytes() >= (2 << 30):
                _p.free_all_blocks()

    # 7. Batched multi-size Coset-4 Basefold opening (GPU-accelerated + streaming lazy weights!)
    pcs_lay = MP.MultiPcsLayout(n=n_max, n_groups=len(groups), queries=queries, group_ns=tuple(group_ns))
    weights = []
    group_claims = []

    def _build_w_r2(gi: int, ng: int, items_t, mus_t, eng):
        glen = 1 << ng
        if sc_B is not CPU and eng is not None and hasattr(eng, "cp") and ng >= 16:
            W_d = sc_B.zeros_e(glen)
            tables = {}
            for spec, mu in zip(items_t, mus_t):
                pl = placements[spec[1]]
                kind = spec[0]
                if kind in ("pt", "sh"):
                    shift = spec[3] if kind == "sh" else 0
                    tables.setdefault((pl.nbits, spec[2], shift), []).append((pl.offset, mu))
                else:
                    lw = FE._claim_weight_table(spec, pl.nbits)
                    lw_d = sc_B.asarray(np.ascontiguousarray(lw.T, dtype=np.uint64))
                    sz = 1 << pl.nbits
                    sc_B.eaxpy_(W_d[:, pl.offset:pl.offset + sz], lw_d, mu)
            for (nb, point, shift), terms in tables.items():
                lw_d = Z.shift_table(sc_B, list(point), shift, nb) if shift else sc_B.eq_table(list(point))
                sz = 1 << nb
                for off, mu in terms:
                    sc_B.eaxpy_(W_d[:, off:off + sz], lw_d, mu)
            out_d = eng.cp.ascontiguousarray(W_d.T, dtype=eng.cp.uint64)
            del W_d
            return out_d
        W_g = np.zeros((glen, 3), dtype=np.uint64)
        w_cache_cpu = {}
        for spec, mu in zip(items_t, mus_t):
            pl = placements[spec[1]]
            kind = spec[0]
            if kind in ("pt", "sh"):
                ck = (kind, pl.nbits, spec[2], spec[3] if kind == "sh" else 0)
                lw = w_cache_cpu.get(ck)
                if lw is None:
                    lw = FE._claim_weight_table(spec, pl.nbits)
                    if len(w_cache_cpu) < 512:
                        w_cache_cpu[ck] = lw
            else:
                lw = FE._claim_weight_table(spec, pl.nbits)
            scaled = MP._fp3_mul_scalar_host(lw, mu)
            sz = 1 << pl.nbits
            W_g[pl.offset:pl.offset + sz] = MP._fp3_add_dev(None, W_g[pl.offset:pl.offset + sz], scaled)
        w_cache_cpu.clear()
        return W_g

    for gi in range(len(groups)):
        cl = claims[gi]
        ng = group_ns[gi]
        tr.absorb_bytes(struct.pack("<I", len(cl.items)))
        mus = [tr.squeeze_fp3() for _ in range(len(cl.items))]
        y_g = ZERO
        for val, mu in zip(cl.vals, mus):
            y_g = hadd(y_g, hmul(mu, val))
        group_claims.append(y_g)
        items_t, mus_t = tuple(cl.items), tuple(mus)
        if ng >= stream_min_n:
            weights.append(lambda eng, _gi=gi, _ng=ng, _it=items_t, _mu=mus_t: BO.pcs_weight(
                lambda e: _build_w_r2(_gi, _ng, _it, _mu, e), _ng, _it, _mu, placements, sc_B, eng))
        else:
            _eng_w = engine if (sc_B is not CPU) else None
            W_g = BO.pcs_weight(lambda e: _build_w_r2(gi, ng, items_t, mus_t, e), ng, items_t, mus_t, placements,
                                sc_B, _eng_w)
            if engine is not None and hasattr(engine, "cp") and not isinstance(W_g, np.ndarray):
                from . import cuda_engine as CE
                W_g = np.ascontiguousarray(CE._host(engine, W_g), dtype=np.uint64)
            weights.append(W_g)

    pcs_pf = MP.prove_multi_open(pcs_lay, groups, weights, group_claims, tr, engine=engine, rng=rng)
    body += pcs_pf

    c_p = int(profile["c_p"])
    used = len(body)
    total_len = len(hdr) + used
    if total_len > c_p:
        raise ValueError(f"Relation 2 v2 body {total_len} B exceeds profile C_p = {c_p} B")
    container = bytes(hdr) + bytes(body) + bytes(c_p - total_len)
    assert len(container) == c_p
    return Relation2Artifacts(
        container=container,
        desc=raw_desc,
        circuit_root=c_root,
        stmt_digest=s_dig,
        body_used=used,
        profile_name=profile["name"],
        public_inputs=raw_pub,
    )


def prove_relation2_multiphase_batched(
    instances,
    *,
    engine,
    profile: dict = LLM_STD_V1,
    queries: int = 128,
    gkr_masks: int = 8,
    gkr_max_s: int = 26,
    n_group: int | None = None,
    _allow_weak_queries_for_test: bool = False,
    return_stats: bool = False,
):
    """Prove B independent Relation 2 v2 instances sharing one static `CircuitDesc` with TRUE vectorized
    cross-request kernels.

    `instances` is a list of dicts with the per-request arguments of `prove_relation2_multiphase`
    (`cir`, `phase_plan`, `challenge_atoms`, `stmt_bytes`, and optionally `public_vals`, `public_seqs`,
    `public_horner_atoms`, `rng`). Every request runs its own `Fpn2Transcript` and draws its own fresh
    OS-CSPRNG masks; the B provers advance in lock step and each heavy kernel (batched multi-size RS
    encoding + coset Merkle trees, masked LogUp-GKR fraction trees and layer rounds, symbolic sumcheck
    rounds, Basefold pair sums / halvings and `fold4` rounds) runs ONCE over the stacked `(B, ...)` batch.
    Returns B standard, individually verifiable `FPN2` containers (and the kernel statistics)."""
    if engine is None:
        raise ValueError("batched proving requires an engine (CudaEngine or HostEngine)")
    ensure_threadsafe_dsl_interning()

    def make(inst):
        kw = dict(inst)
        return lambda: prove_relation2_multiphase(
            kw.pop("cir"), kw.pop("phase_plan"), kw.pop("challenge_atoms"), kw.pop("stmt_bytes"),
            profile=profile, engine=engine, queries=queries, gkr_masks=gkr_masks, gkr_max_s=gkr_max_s,
            n_group=n_group, _allow_weak_queries_for_test=_allow_weak_queries_for_test, **kw,
        )

    from . import cuda_engine as CE
    arts, rdv = CE.run_lockstep_batch(engine, [make(i) for i in instances])
    return (arts, rdv.stats()) if return_stats else arts
