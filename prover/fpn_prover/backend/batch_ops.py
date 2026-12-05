# SPDX-License-Identifier: Apache-2.0
"""C4 cross-request batched host+device operators for lock-step `BatchProver` threads.

The lock-step design (`cuda_engine.KernelRendezvous`) only batched the heavy kernels; every request still ran its
own Python loops over thousands of sumcheck tables / claim views and issued its own small device launches inside
GIL-serialized sections, so host time grew linearly in B and per-thread device caches (budget / B) thrashed.

The operators here take the SAME per-request inputs as the single-request code path (`dsl._materialize`,
`dsl._claim_values`, ...), verify that the B requests share one static structure (same envelope -> same circuit),
walk that structure ONCE, and evaluate every table / claim for all B requests with one batched device pass over
stacked `(B, 3, n)` arrays.  Values are bit-identical to the single-request path: every per-request quantity
(witness cells, Fiat-Shamir challenges, eq points, lambda-scaled coefficients, blinding masks) stays per request,
only the structural walk and the kernel launches are shared.  Each request keeps its own transcript.

Requests whose structure differs (never expected within one envelope) simply land in different rendezvous groups
and are processed separately, still exactly.
"""
from __future__ import annotations

import numpy as np

from . import cuda_engine as CE
from .field import ONE, P, ZERO
from ..circuit import dsl as Z


# ----------------------------------------------------------------------------- structure
def _atom_sig(a):
    if isinstance(a, Z.EqP):
        return ("eq", len(a.point), a.varmap, a.fixed)
    return a.key


def ordered_lins(total):
    """Unique `Lin` factors of an `Ex` in first-occurrence order (the order `dsl._sc_terms` / `_materialize` use)."""
    seen, out = {}, []
    for _c, f in total.terms:
        for l, _p in f:
            k = l.key
            if k not in seen:
                seen[k] = len(out)
                out.append(l)
    return out, seen


def structure_signature(total, nv):
    """Value-independent structure of a sumcheck instance (rendezvous grouping key)."""
    lins, index = ordered_lins(total)
    lsig = tuple((l.const == ZERO, tuple(_atom_sig(a) for a, _c in l.items.values()), Z._lin_block(l, nv))
                 for l in lins)
    tsig = tuple(tuple((index[l.key], int(p)) for l, p in f) for _c, f in total.terms)
    return hash((nv, lsig, tsig)), (lins, index)


# ----------------------------------------------------------------------------- stacked sources
class _SrcCache:
    """LRU of stacked `(B, 3, N)` device sources keyed by (vector, batch identity); shared by batched operators."""

    def __init__(self, budget):
        self.budget = int(budget)
        self.used = 0
        self.d = {}

    def get(self, key):
        hit = self.d.pop(key, None)
        if hit is not None:
            self.d[key] = hit
        return hit

    def put(self, key, arr):
        size = int(arr.nbytes)
        while self.d and self.used + size > self.budget:
            old = self.d.pop(next(iter(self.d)))
            self.used -= int(old.nbytes)
        if size <= self.budget:
            self.d[key] = arr
            self.used += size
        return arr

    def clear(self):
        self.d.clear()
        self.used = 0


def _src_cache(engine):
    rdv = CE.current_executor_rendezvous()
    st = rdv.shared if rdv is not None else {}
    c = st.get("src_cache")
    if c is None:
        free = CE.available_vram(engine) if engine is not None else 0
        c = st["src_cache"] = _SrcCache(max(1 << 30, min(24 << 30, int(free * 0.30))))
    return c


def _vec_key(a):
    return ("U", a.vec.name) if a.public else ("C", a.vec.id)


def _packed_rows(a):
    pk = getattr(a.vec.ext_gen, "_packed_group", None) if not a.public else None
    if pk is None:
        return None
    grp, off = pk
    if grp.cells is None:
        return None
    return grp.cells[off:off + a.vec.N]


def stacked_source(Bk, atoms, vcaches, ident, engine=None):
    """`(B, 3, N)` device array of the views' underlying vectors (one H2D for packed host cells)."""
    cache = _src_cache(engine)
    key = (_vec_key(atoms[0]), ident)
    hit = cache.get(key)
    if hit is not None:
        return hit
    cp = Bk.xp
    pks = [getattr(a.vec.ext_gen, "_packed_group", None) if not a.public else None for a in atoms]
    if all(pk is not None and getattr(pk[0], "dev_fn", None) is not None for pk in pks):
        n = atoms[0].vec.N
        src = cp.empty((len(atoms), 3, n), dtype=cp.uint64)
        for b, (grp, off) in enumerate(pks):
            d = grp.dev_fn(off, n)
            src[b] = d.T
            del d
        return cache.put(key, src)
    rows = [_packed_rows(a) for a in atoms]
    if all(r is not None for r in rows):
        host = np.stack(rows)                          # (B, N, 3) host gather (GIL-free memcpy)
        dev = cp.asarray(host)
        del host
        src = cp.ascontiguousarray(dev.transpose(0, 2, 1))
        del dev
    else:
        src = cp.stack([Z._atom_src(Bk, a, vc) for a, vc in zip(atoms, vcaches)])
    return cache.put(key, src)


# ----------------------------------------------------------------------------- batched tables
def _per_b(cp, vals):
    if isinstance(vals, _Dev):
        return vals.limbs
    arr = np.asarray([[int(x) % P for x in v] for v in vals], dtype=np.uint64)
    d = cp.asarray(arr)
    return d[:, 0:1], d[:, 1:2], d[:, 2:3]


class _Dev:
    """Per-request Fp3 scalars already resident on the device as (B, 1) limb views."""
    __slots__ = ("limbs", "all_one")

    def __init__(self, limbs, all_one):
        self.limbs, self.all_one = limbs, all_one


class _CoefBank:
    """Collect many per-request scalar lists, upload them with ONE host->device copy, hand out (B, 1) views."""

    def __init__(self, nb):
        self.nb = nb
        self.rows = []
        self.ones = []
        self.dev = None

    def add(self, vals):
        self.rows.append([[int(x) % P for x in v] for v in vals])
        self.ones.append(all(v == ONE for v in vals))
        return len(self.rows) - 1

    def upload(self, cp):
        if self.rows:
            self.dev = cp.asarray(np.asarray(self.rows, dtype=np.uint64).reshape(len(self.rows), self.nb, 3))
        return self

    def __getitem__(self, k):
        d = self.dev[k]
        return _Dev((d[:, 0:1], d[:, 1:2], d[:, 2:3]), self.ones[k])


def _eq_batch(Bk, pts):
    """(B, 3, 2^k) eq tables of B points (one launch per variable when the backend has the batched kernel)."""
    if hasattr(Bk, "eq_table_batch"):
        return Bk.eq_table_batch(pts)
    return Bk.xp.stack([Bk.eq_table(pt) for pt in pts])


def _limbs(T):
    return T[:, 0], T[:, 1], T[:, 2]


def _scale_rows(cp, T, cos):
    """T (B, 3, n) * per-request Fp3 scalars -> new (B, 3, n) (one fused launch)."""
    from . import field_gpu as FG
    out = cp.empty_like(T)
    FG._emul(*_limbs(T), *_per_b(cp, cos), *_limbs(out))
    return out


def _axpy_rows(cp, dst, T, cos):
    """dst (B, 3, n) += T * per-request scalars, in place (one fused launch)."""
    from . import field_gpu as FG
    if (cos.all_one if isinstance(cos, _Dev) else all(c == ONE for c in cos)):
        FG._eadd(*_limbs(dst), *_limbs(T), *_limbs(dst))
    else:
        FG._eaxpy(*_limbs(T), *_per_b(cp, cos), *_limbs(dst))


def _addc_rows(cp, dst, consts):
    from . import field_gpu as FG
    FG._eadd(*_limbs(dst), *_per_b(cp, consts), *_limbs(dst))


def _emul_rows(cp, a, b):
    from . import field_gpu as FG
    out = cp.empty(a.shape, dtype=cp.uint64)
    FG._emul(*_limbs(a), *_limbs(b), *_limbs(out))
    return out


_VALUE_FREE_PUBS = (Z.SelLt, Z.IndexP)


def batched_atom_table(Bk, nv, atoms, blk, vcaches, ident, engine=None):
    """Table of atom `atoms[b]` (same structure for all b) on block `blk` for every request -> (B, 3, 2^m)."""
    cp = Bk.xp
    nb = len(atoms)
    off, m = blk
    a0 = atoms[0]
    if Z._is_view(a0):
        kind, lo, hi = a0.analyze_block(off, m)
        if kind == "empty":
            return cp.zeros((nb, 3, 1 << m), dtype=cp.uint64)
        src = stacked_source(Bk, atoms, vcaches, ident, engine)
        if kind == "contig":
            return cp.ascontiguousarray(src[:, :, lo:hi])
        y, ok = a0.index_map(nv, cp, blk)
        if a0.shift:
            y = y + a0.shift
            ok &= (y < (1 << a0.vec.nbits)) & (y >= 0)
            y = cp.where(ok, y, 0)
        out = src[:, :, y]
        return out * ok.astype(np.uint64)[None, None, :]
    if isinstance(a0, _VALUE_FREE_PUBS):
        t = a0.table(Bk, nv, blk)
        return cp.ascontiguousarray(cp.broadcast_to(t[None], (nb,) + t.shape))
    return cp.stack([a.table(Bk, nv, blk) for a in atoms])


def materialize_batch(Bk, lins_b, nv, vcaches, ident, engine=None):
    """Stacked tables `[[off, (B, 3, 2^m)], ...]` for the aligned unique lins `lins_b[b][j]` of B requests
    (bit-identical to `dsl._materialize` per request)."""
    cp = Bk.xp
    nb = len(lins_b)
    bank = _CoefBank(nb)
    plan = []
    for j, l0 in enumerate(lins_b[0]):
        ls = [lb[j] for lb in lins_b]
        items = [list(l.items.values()) for l in ls]
        terms = []
        for i in range(len(items[0])):
            cos = [it[i][1] for it in items]
            terms.append(([it[i][0] for it in items], None if all(c == ONE for c in cos) else bank.add(cos)))
        kc = bank.add([l.const for l in ls]) if l0.const != ZERO else None
        plan.append((l0, terms, kc))
    bank.upload(cp)
    out = []
    for l0, terms, kc in plan:
        off, m = Z._lin_block(l0, nv)
        if len(terms) == 1 and l0.const == ZERO:
            atoms, k = terms[0]
            T = batched_atom_table(Bk, nv, atoms, (off, m), vcaches, ident, engine)
            if k is not None:
                T = _scale_rows(cp, T, bank[k])
            out.append([off, T])
            continue
        acc = cp.zeros((nb, 3, 1 << m), dtype=cp.uint64)
        for atoms, k in terms:
            a0 = atoms[0]
            ao, am = a0.block(nv) if (l0.const == ZERO) else (off, m)
            if am > m or (ao >> m) != (off >> m):
                ao, am = off, m
            T = batched_atom_table(Bk, nv, atoms, (ao, am), vcaches, ident, engine)
            _axpy_rows(cp, acc[:, :, ao - off:ao - off + (1 << am)], T, bank[k] if k is not None else _ONES)
            del T
        if kc is not None:
            _addc_rows(cp, acc, bank[kc])
        out.append([off, acc])
    return out


_ONES = _Dev(None, True)


def table_bytes(lins, nv):
    return sum((1 << Z._lin_block(l, nv)[1]) * 24 for l in lins)


# ----------------------------------------------------------------------------- op: materialize + sumcheck
def sumcheck_materialized(Bk, total, nv, D, mask_coef, rho, tr, vcache):
    """Single entry point used by `relation2`: batched across lock-step requests when a rendezvous is active,
    otherwise exactly `_materialize` + `_sumcheck_prove_fpn2`."""
    from . import folded_engine as FE
    rdv = CE.active_rendezvous()
    if rdv is None or rdv.width <= 1 or getattr(Bk, "name", "") != "cupy":
        with CE.py_serial():
            tables = Z._materialize(Bk, total, nv, vcache)
        out = FE._sumcheck_prove_fpn2(Bk, total, nv, D, tables, mask_coef, rho, tr)
        del tables
        return out
    sig, (lins, index) = structure_signature(total, nv)
    return rdv.call("sumcheck_mat", ("sumcheck_mat", nv, D, sig),
                    (Bk, total, nv, D, mask_coef, rho, tr, vcache, lins, index))


@CE.batched_op("sumcheck_mat")
def _exec_sumcheck_mat(engine, payloads):
    from . import folded_engine as FE
    Bk = payloads[0][0]
    cp = Bk.xp
    nv, D = payloads[0][2], payloads[0][3]
    per = 3 * table_bytes(payloads[0][8], nv) + 1
    budget = CE._batch_budget_bytes(engine) or (16 << 30)
    width = max(1, min(len(payloads), budget // per))
    results = []
    for s0 in range(0, len(payloads), width):
        sub = payloads[s0:s0 + width]
        ident = tuple(id(p[7]) for p in sub)
        lins_b = [p[8] for p in sub]
        stacked = materialize_batch(Bk, lins_b, nv, [p[7] for p in sub], ident, engine)
        terms_all = []
        for p in sub:
            idx = p[9]
            terms_all.append([(c, [(idx[l.key], int(pw)) for l, pw in f]) for c, f in p[1].terms])
        results.extend(FE._sumcheck_core(cp, Bk, terms_all, stacked, nv, D, [(p[4], p[5], p[6]) for p in sub]))
        del stacked
    return results


# ----------------------------------------------------------------------------- op: claim values
def claim_values(Bk, atoms, r, vcache):
    """`dsl._claim_values` (MLE of each view at its local point of `r`), batched across lock-step requests."""
    rdv = CE.active_rendezvous()
    if rdv is None or rdv.width <= 1 or getattr(Bk, "name", "") != "cupy":
        with CE.py_serial():
            return Z._claim_values(Bk, atoms, r, vcache)
    sig = hash(tuple((_atom_sig(a), a.shift) for a in atoms))
    return rdv.call("claim_values", ("claim_values", len(atoms), sig), (Bk, atoms, r, vcache))


@CE.batched_op("claim_values")
def _exec_claim_values(engine, payloads):
    Bk = payloads[0][0]
    cp = Bk.xp
    from . import field_gpu as FG
    nb = len(payloads)
    atoms0 = payloads[0][1]
    ident = tuple(id(p[3]) for p in payloads)
    vcaches = [p[3] for p in payloads]
    # group by (vector nbits, shift, structural local point) -> one batched eq table per group
    groups = {}
    for i, a in enumerate(atoms0):
        lp = tuple(v if isinstance(v, tuple) else ("r", v) for v in a.varmap)
        groups.setdefault((a.vec.nbits, a.shift, lp), []).append(i)
    vals = [[None] * len(atoms0) for _ in range(nb)]
    for (nbits, sh, _lp), idx in groups.items():
        pts = [list(p[1][idx[0]].local_point(p[2])) for p in payloads]
        if nbits > Z.CLAIM_CHUNK_BITS:
            for b, p in enumerate(payloads):        # very large vectors: chunked single-request path
                got = Z._claim_values(Bk, [p[1][i] for i in idx], p[2], p[3])
                for i, v in zip(idx, got):
                    vals[b][i] = v
            continue
        W = (cp.stack([Z.shift_table(Bk, pt, sh, nbits) for pt in pts]) if sh
             else _eq_batch(Bk, pts))                                                          # (B, 3, 2^nb)
        for i in idx:
            src = stacked_source(Bk, [p[1][i] for p in payloads], vcaches, ident, engine)       # (B, 3, 2^nb)
            d = cp.stack([dot(src[:, 0], src[:, 1], src[:, 2], W[:, 0], W[:, 1], W[:, 2], axis=1)
                          for dot in (FG._dot0, FG._dot1, FG._dot2)], axis=1)                     # (B, 3)
            for b in range(nb):
                vals[b][i] = d[b]
        del W
    flat = cp.stack([v for row in vals for v in row]).get() if atoms0 else np.zeros((0, 3), dtype=np.uint64)
    n = len(atoms0)
    return [[(int(x[0]), int(x[1]), int(x[2])) for x in flat[b * n:(b + 1) * n]] for b in range(nb)]


# ----------------------------------------------------------------------------- op: GKR leaves
def eval_ex_batch(Bk, exs, nbits, vcaches, ident, engine=None):
    """`folded_engine._eval_ex_on_cube_dev` of aligned expressions `exs[b]` for all requests -> (B, 3, 2^nbits)."""
    cp = Bk.xp
    nb = len(exs)
    lins_idx = [ordered_lins(e) for e in exs]
    tabs = materialize_batch(Bk, [li[0] for li in lins_idx], nbits, vcaches, ident, engine)
    index0 = lins_idx[0][1]
    out = cp.zeros((nb, 3, 1 << nbits), dtype=cp.uint64)
    for ti, (_c0, f0) in enumerate(exs[0].terms):
        cs = [e.terms[ti][0] for e in exs]
        if not f0:
            if any(c != ZERO for c in cs):
                _addc_rows(cp, out, cs)
            continue
        factors = [(tabs[index0[l.key]], p) for l, p in f0]
        start = max(off for (off, _v), _p in factors)
        stop = min(off + v.shape[2] for (off, v), _p in factors)
        if start >= stop:
            continue
        acc = None
        for (off, v), p in factors:
            loc = v[:, :, start - off:stop - off]
            cur = loc
            for _ in range(p - 1):
                cur = _emul_rows(cp, cur, loc)
            acc = cur if acc is None else _emul_rows(cp, acc, cur)
        _axpy_rows(cp, out[:, :, start:stop], acc, cs)
    return out


def _ex_sig(ex, nbits):
    return structure_signature(ex, nbits)[0]


def gkr_leaves(glay, blks, gamma_lu, beta_lu, mask_a, mask_d, Bk, engine, vcache):
    """Single-request GKR leaves (`folded_engine._build_gkr_leaves_direct`); lock-step GPU batches use the fused
    `gkr_leaves_and_prove` operator instead."""
    from . import folded_engine as FE
    with CE.py_serial():
        return FE._build_gkr_leaves_direct(glay, blks, gamma_lu, beta_lu, mask_a, mask_d, B=Bk, engine=engine,
                                           vcache=vcache)


def gkr_leaves_and_prove(glay, blks, gamma_lu, beta_lu, mask_a, mask_d, Bk, engine, vcache, tr, libra_coeffs):
    """Batched GKR leaf construction FUSED with the masked LogUp-GKR proof: the executor processes memory-bounded
    sub-batches (leaves -> fraction tree -> layer sumchecks -> free), so the `(2^s, 6)` leaves of all B requests never
    have to be resident (or spilled to host RAM) at once.  Returns `MultiGkrProofResult` (same as the single path)."""
    sig = hash((glay.s, glay.m_mask, tuple(
        (b.offset, b.nbits, b.tid, len(b.cols), b.num_ex is None,
         None if b.num_ex is None else _ex_sig(b.num_ex, b.nbits), tuple(_ex_sig(c, b.nbits) for c in b.cols))
        for b in blks)))
    rdv = CE.active_rendezvous()
    return rdv.call("gkr_fused", ("gkr_fused", sig),
                    (glay, blks, gamma_lu, beta_lu, mask_a, mask_d, Bk, engine, vcache, tr, libra_coeffs))


def gkr_fused_available(Bk, engine) -> bool:
    rdv = CE.active_rendezvous()
    return (rdv is not None and rdv.width > 1 and getattr(Bk, "name", "") == "cupy" and engine is not None
            and hasattr(engine, "cp"))


@CE.batched_op("gkr_fused")
def _exec_gkr_fused(engine, payloads):
    from . import folded_engine as FE
    glay = payloads[0][0]
    per = int(glay.n_leaves) * 48 * 4            # leaves + fraction tree (~2x) + round temporaries
    budget = CE._batch_budget_bytes(engine) or (16 << 30)
    width = max(1, min(len(payloads), budget // max(1, per)))
    out = []
    for s0 in range(0, len(payloads), width):
        sub = payloads[s0:s0 + width]
        leaves = _exec_gkr_leaves(engine, [p[:9] for p in sub])          # contiguous views of one (w, 2^s, 6)
        res = FE._exec_gkr_batch(engine, [(glay, lv, p[9], p[10], p[4], p[5], engine) for lv, p in zip(leaves, sub)])
        del leaves
        out.extend(res)
        if engine is not None and hasattr(engine, "cp"):
            engine.cp.get_default_memory_pool().free_all_blocks()
    return out


def _exec_gkr_leaves(engine, payloads):
    """Batched `_build_gkr_leaves_direct` of aligned requests -> per-request views of one `(B, 2^s, 6)` array."""
    from .field import hmul, hsub
    glay = payloads[0][0]
    Bk = payloads[0][6]
    cp = Bk.xp
    nb = len(payloads)
    N = glay.n_leaves
    ident = tuple(id(p[8]) for p in payloads)
    vcaches = [p[8] for p in payloads]
    leaves = cp.zeros((nb, N, 6), dtype=cp.uint64)
    leaves[:, :, 3] = 1
    blks_b = [p[1] for p in payloads]
    for j, blk in enumerate(blks_b[0]):
        sz = 1 << blk.nbits
        off = blk.offset
        if blk.num_ex is None:
            leaves[:, off:off + sz, 0] = 1
            leaves[:, off:off + sz, 1:3] = 0
        else:
            num = eval_ex_batch(Bk, [bb[j].num_ex for bb in blks_b], blk.nbits, vcaches, ident, engine)
            leaves[:, off:off + sz, 0:3] = num.transpose(0, 2, 1)
            del num
        fp = cp.zeros((nb, 3, sz), dtype=cp.uint64)
        if blk.tid % P:
            fp[:, 0, :] = np.uint64(blk.tid % P)
        bps = [p[3] for p in payloads]
        for ci in range(len(blk.cols)):
            col = eval_ex_batch(Bk, [bb[j].cols[ci] for bb in blks_b], blk.nbits, vcaches, ident, engine)
            _axpy_rows(cp, fp, col, bps)
            del col
            bps = [hmul(bp, p[3]) for bp, p in zip(bps, payloads)]
        # den = gamma - fp, written straight into the (strided) leaf columns 3..5
        from . import field_gpu as FG
        g = _per_b(cp, [p[2] for p in payloads])
        sl = leaves[:, off:off + sz]
        FG._esub(*g, *_limbs(fp), sl[:, :, 3], sl[:, :, 4], sl[:, :, 5])
        del fp
    left_idx, right_idx = glay.mask_leaf_indices
    last = glay.m_mask - 1
    for b, p in enumerate(payloads):
        mask_a, mask_d = p[4], p[5]
        mask_l = np.zeros((glay.m_mask, 6), dtype=np.uint64)
        mask_r = np.zeros((glay.m_mask, 6), dtype=np.uint64)
        for m in range(glay.m_mask):
            am = tuple(int(v) for v in mask_a[m])
            dm = tuple(int(v) for v in mask_d[m])
            if m < last:
                mask_l[m, :3], mask_l[m, 3:] = am, dm
                mask_r[m, :3], mask_r[m, 3:] = hsub(ZERO, am), dm
            else:
                mask_l[m, :3], mask_l[m, 3:] = ZERO, dm
                mask_r[m, :3], mask_r[m, 3:] = ZERO, am
        leaves[b, left_idx[0]:left_idx[-1] + 1] = cp.asarray(mask_l)
        leaves[b, right_idx[0]:right_idx[-1] + 1] = cp.asarray(mask_r)
    return [leaves[b] for b in range(nb)]


# ----------------------------------------------------------------------------- op: PCS claim weights
def pcs_weight(build_single, ng, items_t, mus_t, placements, Bk, eng):
    """Group claim-weight vector `W_g = sum_k mu_k * weight(spec_k)` (device `(2^ng, 3)`), batched across
    lock-step requests; `build_single(eng)` is the exact single-request builder used otherwise."""
    rdv = CE.active_rendezvous()
    if (rdv is None or rdv.width <= 1 or getattr(Bk, "name", "") != "cupy" or eng is None or not hasattr(eng, "cp")
            or ng < 16):
        return build_single(eng)
    sig = hash((ng, tuple((s[0], s[1], len(s[2]), s[3] if s[0] in ("sh", "pw") else 0) for s in items_t)))
    return rdv.call("pcs_weight", ("pcs_weight", ng, sig), (ng, items_t, mus_t, placements, Bk))


@CE.batched_op("pcs_weight")
def _exec_pcs_weight(engine, payloads):
    Bk = payloads[0][4]
    cp = Bk.xp
    glen = 1 << payloads[0][0]
    free = CE.available_vram(engine) if engine is not None else 0
    width = max(1, min(len(payloads), int(free * 0.4) // max(1, glen * 24 * 3))) if free else len(payloads)
    out = []
    for s0 in range(0, len(payloads), width):
        out.extend(_pcs_weight_sub(engine, payloads[s0:s0 + width]))
    return out


def _pcs_weight_sub(engine, payloads):
    from . import folded_engine as FE
    Bk = payloads[0][4]
    cp = Bk.xp
    nb = len(payloads)
    ng = payloads[0][0]
    glen = 1 << ng
    Wt = cp.zeros((nb, glen, 3), dtype=cp.uint64)      # final row layout: request b gets the contiguous Wt[b]
    W = Wt.transpose(0, 2, 1)                           # (B, 3, glen) strided limb view (no copy)
    items0, pl0 = payloads[0][1], payloads[0][3]
    bank = _CoefBank(nb)
    for k in range(len(items0)):
        bank.add([p[2][k] for p in payloads])
    bank.upload(cp)
    # eq / shift tables shared exactly as the single-request builder shares them (same point & shift), but
    # evaluated for all requests at once; the grouping is validated per request.
    groups: dict = {}
    for k, spec in enumerate(items0):
        if spec[0] in ("pt", "sh"):
            shift = spec[3] if spec[0] == "sh" else 0
            groups.setdefault((pl0[spec[1]].nbits, spec[2], shift), []).append(k)
    aligned = all(len({p[1][k][2] for k in ks}) == 1 for p in payloads[1:] for ks in groups.values())
    for k, spec in enumerate(items0):
        if spec[0] not in ("pt", "sh"):
            pl = pl0[spec[1]]
            sz = 1 << pl.nbits
            T = cp.stack([cp.asarray(np.ascontiguousarray(FE._claim_weight_table(p[1][k], pl.nbits).T,
                                                          dtype=np.uint64)) for p in payloads])
            _axpy_rows(cp, W[:, :, pl.offset:pl.offset + sz], T, bank[k])
            del T
    if aligned:
        for (nbits, _pt, shift), ks in groups.items():
            pts = [list(p[1][ks[0]][2]) for p in payloads]
            T = (cp.stack([Z.shift_table(Bk, pt, shift, nbits) for pt in pts]) if shift else _eq_batch(Bk, pts))
            sz = 1 << nbits
            for k in ks:
                off = pl0[items0[k][1]].offset
                _axpy_rows(cp, W[:, :, off:off + sz], T, bank[k])
            del T
    else:
        for k, spec in enumerate(items0):
            if spec[0] not in ("pt", "sh"):
                continue
            nbits = pl0[spec[1]].nbits
            shift = spec[3] if spec[0] == "sh" else 0
            T = cp.stack([Z.shift_table(Bk, list(p[1][k][2]), shift, nbits) if shift
                          else Bk.eq_table(list(p[1][k][2])) for p in payloads])
            off = pl0[spec[1]].offset
            _axpy_rows(cp, W[:, :, off:off + (1 << nbits)], T, bank[k])
            del T
    del W
    return [Wt[b] for b in range(nb)]


# ----------------------------------------------------------------------------- batch-scoped cache release
def release_shared_barrier():
    """All lock-step requests reach this point -> drop batch-scoped device caches (stacked sources)."""
    rdv = CE.active_rendezvous()
    if rdv is None or rdv.width <= 1:
        return
    rdv.call("release_shared", ("release_shared",), None)


@CE.batched_op("release_shared")
def _exec_release_shared(engine, payloads):
    rdv = CE.current_executor_rendezvous()
    if rdv is not None:
        c = rdv.shared.pop("src_cache", None)
        if c is not None:
            c.clear()
    if engine is not None and hasattr(engine, "cp"):
        engine.cp.get_default_memory_pool().free_all_blocks()
    return [None] * len(payloads)
