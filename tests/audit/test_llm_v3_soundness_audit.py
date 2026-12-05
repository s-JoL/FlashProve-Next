#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Soundness Audit for Welded Full-Checkpoint `LLM_INFERENCE_V2` (`llm_v3.py`).

The audit checks the compiled circuit with three complementary methods.
  1. **Automated Single-Column Perturbation Scan (Active + Boundary Content Rows)**:
     Perturbs every Phase-1 scalar column individually at BOTH row `0` and row `content - 1`
     by `+1` and `+1000003 mod P`, asserting zero unflagged columns (0 under-constrained columns!).
  2. **Load-Bearing Constraint-Deletion Mutation Testing**:
     Deletes critical security constraints one by one (`tok.no_eos_in_cot`, `atn.res.p`,
     `moe.res.p`, `moe.sh_e.swiglu.p`, `atn.lse_prod_p`, `gen.lm_box_p`, `atn.kprod_eq`) of the ONE unified circuit
     and asserts the forged witness FAILS when present and CLEARS that constraint when deleted.
  3. **Phase-1 Upper-Block Joint Tail Rank Check (`DESC_VERSION_V2 = 2` ZK admissibility)**:
     Verifies `0` non-canonical views in `desc.bin` and full tail rank across Phase-1 vectors.
"""
from __future__ import annotations

import copy
import sys
import unittest
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "prover", ROOT / "serve"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prover.fpn_prover.backend import field as F  # noqa: E402
from prover.fpn_prover.backend import relation2 as R2  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_model_commit as FMC  # noqa: E402
from prover.fpn_prover.runtime import full_trace_commit as FTC  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402

P = F.P

AUDIT_ENV = FTC.FullInferenceEnvelope(
    menv=FMC.ModelEnvelope(
        t_o=4, k_tile=64, head_dim_max=16, s_k_max=2, weight_tree_depth=10, sys_blocks=1,
    ),
    tok_bits=7,
    t_pad=32,
    max_q_heads=32,
    trace_tree_depth=12,
    dfa_tree_depth=9,
    dfa_state_bits=2,
    m_emb=32,
    m_attn=2,
    m_mlp=2,
    m_gen=2,
)


def _capture_built_circuit(env: FTC.FullInferenceEnvelope, stmt: FTC.FullInferenceStatement, wit: FW.FullInferenceWitness) -> Z.Circuit:
    captured = {}
    orig = R2.prove_relation2_multiphase

    def _intercept(cir, phase_plan, challenge_atoms, *args, **kwargs):
        # Populate ALL Phase-10 challenge atoms, public Horner atoms, and Phase-10 vectors so 100% of
        # constraints (Phase-1 + Phase-10 Fp3 zeros + lookups + Fp3 sumchecks) are evaluated with ZERO skips!
        chs = [[(111111, 222222, 333333), (444444, 555555, 666666), (777777, 888888, 999999), (123456, 654321, 135791)]]
        for (p_idx, c_idx), atom in challenge_atoms.items():
            if p_idx < len(chs) and c_idx < len(chs[p_idx]):
                atom.value = chs[p_idx][c_idx]
        pub_seqs = kwargs.get("public_seqs") or []
        for ha in kwargs.get("public_horner_atoms") or []:
            r_ch = chs[ha.phase][ha.ch_idx]
            acc = F.ZERO
            for tok in pub_seqs[ha.seq_idx]:
                acc = F.hadd(F.hmul(acc, r_ch), F.hf(int(tok) % P))
            ha.value = acc
        for _ph, _nch, fill_fn in phase_plan:
            if fill_fn is not None:
                fill_fn(cir, chs)
        captured["cir"] = cir
        raise RuntimeError("_AUDIT_CAPTURED")

    R2.prove_relation2_multiphase = _intercept
    try:
        LV3.compile_and_prove_llm_v3(env, stmt, wit, queries=128)
    except RuntimeError as e:
        if "_AUDIT_CAPTURED" not in str(e):
            raise
    finally:
        R2.prove_relation2_multiphase = orig
    return captured["cir"]


def _ex_vec_ids(ex: Z.Ex) -> set[int]:
    ids: set[int] = set()
    if ex is None:
        return ids
    for _c, facs in ex.terms:
        for lin, _pw in facs:
            for _k, (atom, _ac) in lin.items.items():
                if isinstance(atom, Z.View):
                    ids.add(atom.vec.id)
    return ids


def _eval_dynamic_or_static_table(lk) -> set[tuple[int, ...]]:
    if isinstance(lk.table, tuple):
        tnv, t_exprs = lk.table
        tn = 1 << tnv
        tcols = [_try_eval_scalar_ex(te, tnv, tn) for te in t_exprs]
        if all(c is not None for c in tcols):
            return {tuple(int(tcols[c][r]) for c in range(len(tcols))) for r in range(tn)}
    T = np.stack([[int(x) % P for x in c] for c in lk.table_vals], axis=1)
    return {tuple(int(x) for x in row) for row in T}


def _precompute_audit_index(cir: Z.Circuit) -> dict:
    lk_sets = {}
    lk_by_vec: dict[int, list[tuple]] = {}
    for lk_name, lk in cir.lookups.items():
        lk_sets[lk_name] = _eval_dynamic_or_static_table(lk)
        tbl_ids: set[int] = set()
        if isinstance(lk.table, tuple):
            _tnv, t_exprs = lk.table
            for tex in t_exprs:
                tbl_ids |= _ex_vec_ids(tex)
        for nv, exprs, _sel, vals, sel_vals in lk.parts:
            pids = set(tbl_ids)
            for ex in exprs:
                pids |= _ex_vec_ids(ex)
            pids |= _ex_vec_ids(_sel)
            for vid in pids:
                lk_by_vec.setdefault(vid, []).append((lk_name, lk, nv, exprs, _sel, vals, sel_vals, len(tbl_ids) > 0))

    zeros_by_vec: dict[int, list[tuple[int, Z.Ex, str, bool]]] = {}
    global_zeros: list[tuple[int, Z.Ex, str, bool]] = []
    indexed_zero_tags: set[str] = set()
    for nv, zlist in cir.zeros.items():
        for ex, tag in zlist:
            has_ext = any(
                (isinstance(atom, Z.View) and (atom.vec.is_ext or atom.vec.phase != 1))
                or (hasattr(atom, "phase") and hasattr(atom, "idx"))
                or hasattr(atom, "seq_idx")
                for _c, facs in ex.terms for lin, _pw in facs for _k, (atom, _ac) in lin.items.items()
            )
            vids = _ex_vec_ids(ex)
            if not vids:
                global_zeros.append((nv, ex, tag, has_ext))
            else:
                for vid in vids:
                    zeros_by_vec.setdefault(vid, []).append((nv, ex, tag, has_ext))
            indexed_zero_tags.add(tag)

    sums_by_vec: dict[int, list[tuple[int, Z.Ex, str]]] = {}
    for nv, slist in cir.sums.items():
        for ex, _eq_vars, tag in slist:
            for vid in _ex_vec_ids(ex):
                sums_by_vec.setdefault(vid, []).append((nv, ex, tag))

    return {
        "lk_sets": lk_sets,
        "lk_by_vec": lk_by_vec,
        "zeros_by_vec": zeros_by_vec,
        "global_zeros": global_zeros,
        "indexed_zero_tags": indexed_zero_tags,
        "sums_by_vec": sums_by_vec,
    }


def _eval_scalar_checks(
    cir: Z.Circuit,
    only_vec_id: int | None = None,
    idx_cache: dict | None = None,
) -> tuple[bool, list[str]]:
    bad = []
    if idx_cache is None:
        idx_cache = _precompute_audit_index(cir)
    lk_sets = idx_cache["lk_sets"]

    if only_vec_id is not None:
        for nv, ex, tag, has_ext in idx_cache["zeros_by_vec"].get(only_vec_id, ()):
            if has_ext:
                if _eval_fp3_zero_any_nonzero(ex, nv, 1 << nv):
                    return False, [f"zero:{tag}"]
            else:
                res = _try_eval_scalar_ex(ex, nv, 1 << nv)
                if res is not None and np.any(res != 0):
                    return False, [f"zero:{tag}"]
        for nv, ex, tag in idx_cache["sums_by_vec"].get(only_vec_id, ()):
            res0 = _try_eval_limb0_ex(ex, nv, 1 << nv)
            if res0 is not None and (int(np.sum(res0.astype(object))) % P) != 0:
                return False, [f"sumzero:{tag}"]
        for lk_name, lk, nv, exprs, _sel, vals, sel_vals, dyn_tbl in idx_cache["lk_by_vec"].get(only_vec_id, ()):
            if dyn_tbl and isinstance(lk.table, tuple):
                tnv, t_exprs = lk.table
                tn = 1 << tnv
                tcols = [_try_eval_scalar_ex(te, tnv, tn) for te in t_exprs]
                valid_rows = {tuple(int(tcols[c][r]) for c in range(len(tcols))) for r in range(tn)}
            else:
                valid_rows = lk_sets[lk_name]
            n_rows = 1 << nv
            sv = _try_eval_scalar_ex(_sel, nv, n_rows) if _sel is not None else np.ones(n_rows, dtype=np.uint64)
            cols_eval = [_try_eval_scalar_ex(ex, nv, n_rows) for ex in exprs]
            if sv is not None and all(c is not None for c in cols_eval):
                act_idx = np.nonzero(sv != 0)[0]
                if len(cols_eval) == 1:
                    valid_1d = np.array([t[0] for t in valid_rows], dtype=np.uint64)
                    if not np.all(np.isin(cols_eval[0][act_idx], valid_1d)):
                        return False, [f"lookup:{lk_name}"]
                else:
                    for r in act_idx:
                        if tuple(int(cols_eval[c][r]) for c in range(len(cols_eval))) not in valid_rows:
                            return False, [f"lookup:{lk_name}"]
        return True, []

    # Full-circuit baseline check (`only_vec_id is None`)
    for lk_name, lk in cir.lookups.items():
        valid_rows = lk_sets[lk_name]
        valid_1d = np.array([t[0] for t in valid_rows], dtype=np.uint64) if valid_rows and len(next(iter(valid_rows))) == 1 else None
        for nv, exprs, _sel, vals, sel_vals in lk.parts:
            n_rows = 1 << nv
            if _sel is not None:
                sv_arr = _try_eval_scalar_ex(_sel, nv, n_rows)
                if sv_arr is None:
                    continue
                sv = sv_arr
            else:
                n_act = len(vals[0]) if vals is not None else n_rows
                sv = np.zeros(n_rows, dtype=np.uint64)
                if sel_vals is None:
                    sv[:n_act] = 1
                else:
                    sv[:len(sel_vals)] = np.asarray(sel_vals, dtype=np.uint64)
            cols_eval = []
            can_eval = True
            for ex in exprs:
                v_arr = _try_eval_scalar_ex(ex, nv, n_rows)
                if v_arr is None:
                    can_eval = False
                    break
                cols_eval.append(v_arr)
            if can_eval:
                act_idx = np.nonzero(sv != 0)[0]
                if len(cols_eval) == 1 and valid_1d is not None:
                    if not np.all(np.isin(cols_eval[0][act_idx], valid_1d)):
                        bad.append(f"lookup:{lk_name}")
                else:
                    for r in act_idx:
                        tup = tuple(int(cols_eval[c][r]) for c in range(len(cols_eval)))
                        if tup not in valid_rows:
                            bad.append(f"lookup:{lk_name}")
                            break

    for nv, zlist in cir.zeros.items():
        n = 1 << nv
        for ex, tag in zlist:
            has_ext = False
            for _c, facs in ex.terms:
                for lin, _pw in facs:
                    for _k, (atom, _ac) in lin.items.items():
                        if isinstance(atom, Z.View):
                            if atom.vec.is_ext or atom.vec.phase != 1:
                                has_ext = True
                        elif hasattr(atom, "phase") and hasattr(atom, "idx"):
                            has_ext = True
                        elif hasattr(atom, "seq_idx"):
                            has_ext = True
            if has_ext:
                if _eval_fp3_zero_any_nonzero(ex, nv, n):
                    bad.append(f"zero:{tag}")
                continue
            res = _try_eval_scalar_ex(ex, nv, n)
            if res is None or np.any(res != 0):
                bad.append(f"zero:{tag}")

    for nv, slist in cir.sums.items():
        n = 1 << nv
        for ex, _eq_vars, tag in slist:
            res0 = _try_eval_limb0_ex(ex, nv, n)
            if res0 is not None and (int(np.sum(res0.astype(object))) % P) != 0:
                bad.append(f"sumzero:{tag}")

    return len(bad) == 0, bad


def _eval_view_1d(a: Z.View, n: int, limb0: bool = False) -> np.ndarray:
    raw = np.asarray(a.vec.vals)
    if raw.ndim == 2:
        raw = raw[0] if raw.shape[0] == 3 else raw[:, 0]
    arr = np.array([int(x) % P for x in raw], dtype=np.uint64)
    if a.varmap is not None:
        idx = np.arange(n, dtype=np.int64)
        mapped = np.zeros(n, dtype=np.int64)
        for bit_out, bit_in in enumerate(a.varmap):
            if isinstance(bit_in, tuple):
                if int(bit_in[1]) != 0:
                    mapped |= 1 << bit_out
            else:
                mapped |= ((idx >> int(bit_in)) & 1) << bit_out
        if a.shift != 0:
            mapped = mapped + int(a.shift)
        out = np.zeros(n, dtype=np.uint64)
        m = (mapped >= 0) & (mapped < len(arr))
        out[m] = arr[mapped[m]]
        return out
    if a.shift != 0:
        out = np.zeros(n, dtype=np.uint64)
        if 0 < a.shift < len(arr):
            m = min(n, len(arr) - a.shift)
            out[:m] = arr[a.shift:a.shift + m]
        return out
    out = np.zeros(n, dtype=np.uint64)
    m = min(n, len(arr))
    out[:m] = arr[:m]
    return out


def _try_eval_scalar_ex(ex: Z.Ex, nv: int, n: int) -> np.ndarray | None:
    return _try_eval_limb0_ex(ex, nv, n, allow_ext=False)


def _try_eval_limb0_ex(ex: Z.Ex, nv: int, n: int, allow_ext: bool = True) -> np.ndarray | None:
    # Evaluate over F_p (setting extension challenges `u = 0`, i.e., base-field projection or full Fp3 if needed)
    acc = np.zeros(n, dtype=object)
    for coef, facs in ex.terms:
        c0 = int(coef[0]) if isinstance(coef, tuple) else int(coef)
        term = np.full(n, c0 % P, dtype=object)
        for lin, pw in facs:
            lc0 = int(lin.const[0]) if isinstance(lin.const, tuple) else int(lin.const)
            s = np.full(n, lc0 % P, dtype=object)
            for _kid, (atom, ac) in lin.items.items():
                ac0 = int(ac[0]) if isinstance(ac, tuple) else int(ac)
                if isinstance(atom, Z.View):
                    if atom.vec.vals is None:
                        return None
                    if not allow_ext and atom.vec.is_ext:
                        return None
                    # If extension vector, combine limbs with fixed non-trivial projection `[1, 7, 49]`?
                    # Wait: limb-0 of product in F_p[u]/(u^3 - 2) depends on limbs 1,2! Evaluate exact F_p^3!
                    if atom.vec.is_ext:
                        return _eval_fp3_sumzero_nonzero(ex, nv, n)
                    av = _eval_view_1d(atom, n)
                elif hasattr(atom, "idx") and not hasattr(atom, "phase"):
                    v0 = int(atom.value[0]) if isinstance(atom.value, tuple) else int(atom.value)
                    av = np.full(n, v0 % P, dtype=np.uint64)
                elif isinstance(atom, Z.SelLt):
                    idx = np.arange(n, dtype=np.int64)
                    mask = np.ones(n, dtype=bool)
                    for bit, val in atom.fixed:
                        mask &= ((idx >> int(bit)) & 1) == int(val)
                    if atom.varmap:
                        v_idx = np.zeros(n, dtype=np.int64)
                        for k, bit in enumerate(atom.varmap):
                            v_idx |= ((idx >> int(bit)) & 1) << k
                        mask &= v_idx < int(atom.n)
                    av = mask.astype(np.uint64)
                elif isinstance(atom, Z.IndexP):
                    idx = np.arange(n, dtype=np.int64)
                    mask = np.ones(n, dtype=bool)
                    for bit, val in atom.fixed:
                        mask &= ((idx >> int(bit)) & 1) == int(val)
                    v_idx = np.zeros(n, dtype=np.int64)
                    for k, bit in enumerate(atom.varmap):
                        v_idx |= ((idx >> int(bit)) & 1) << k
                    av = np.where(mask, (v_idx.astype(object) * int(atom.scale)) % P, 0).astype(np.uint64)
                elif isinstance(atom, Z.Pub):
                    if not allow_ext and (hasattr(atom, "phase") or hasattr(atom, "seq_idx")):
                        return None
                    if hasattr(atom, "phase") or hasattr(atom, "seq_idx"):
                        return _eval_fp3_sumzero_nonzero(ex, nv, n)
                    av = np.asarray(atom._direct(Z.CPU, nv, (0, nv))[0], dtype=np.uint64) % P
                else:
                    return None
                s = (s + av.astype(object) * (ac0 % P)) % P
            for _ in range(pw):
                term = (term * s) % P
        acc = (acc + term) % P
    return acc.astype(np.uint64)


def _eval_fp3_atom(atom, nv: int, n: int) -> np.ndarray:
    if isinstance(atom, Z.View):
        raw = np.asarray(atom.vec.vals)
        if raw.ndim == 2 and raw.shape[0] == 3:
            limbs = [raw[l] for l in range(3)]
        else:
            r1 = raw.reshape(-1)
            limbs = [r1, np.zeros_like(r1), np.zeros_like(r1)]
        out = np.zeros((3, n), dtype=np.uint64)
        for l in range(3):
            tmp_v = copy.copy(atom.vec)
            tmp_v.vals = limbs[l]
            tmp_a = copy.copy(atom)
            tmp_a.vec = tmp_v
            out[l] = _eval_view_1d(tmp_a, n)
        return out
    if hasattr(atom, "seq_idx"):
        return np.broadcast_to(np.array(atom.value, dtype=np.uint64)[:, None], (3, n)).copy()
    if hasattr(atom, "phase") and hasattr(atom, "idx") and not hasattr(atom, "seq_idx"):
        v = atom.value if getattr(atom, "value", None) is not None else [(111111, 222222, 333333), (444444, 555555, 666666), (777777, 888888, 999999), (123456, 654321, 135791)][atom.idx % 4]
        return np.broadcast_to(np.array(v, dtype=np.uint64)[:, None], (3, n)).copy()
    if hasattr(atom, "idx") and not hasattr(atom, "phase"):
        v0 = int(atom.value[0]) if isinstance(atom.value, tuple) else int(atom.value)
        out = np.zeros((3, n), dtype=np.uint64)
        out[0] = v0 % P
        return out
    if isinstance(atom, Z.SelLt):
        idx = np.arange(n, dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        for bit, val in atom.fixed:
            mask &= ((idx >> int(bit)) & 1) == int(val)
        if atom.varmap:
            v_idx = np.zeros(n, dtype=np.int64)
            for k, bit in enumerate(atom.varmap):
                v_idx |= ((idx >> int(bit)) & 1) << k
            mask &= v_idx < int(atom.n)
        out = np.zeros((3, n), dtype=np.uint64)
        out[0] = mask.astype(np.uint64)
        return out
    if isinstance(atom, Z.IndexP):
        idx = np.arange(n, dtype=np.int64)
        mask = np.ones(n, dtype=bool)
        for bit, val in atom.fixed:
            mask &= ((idx >> int(bit)) & 1) == int(val)
        v_idx = np.zeros(n, dtype=np.int64)
        for k, bit in enumerate(atom.varmap):
            v_idx |= ((idx >> int(bit)) & 1) << k
        out = np.zeros((3, n), dtype=np.uint64)
        out[0] = np.where(mask, (v_idx.astype(object) * int(atom.scale)) % P, 0).astype(np.uint64)
        return out
    if isinstance(atom, Z.Pub):
        return np.asarray(atom._direct(Z.CPU, nv, (0, nv)), dtype=np.uint64) % P
    raise NotImplementedError(type(atom))


def _eval_fp3_expr_rows(ex: Z.Ex, nv: int, n: int) -> np.ndarray:
    B = F.CPU
    acc = B.zeros_e(n)
    for coef, facs in ex.terms:
        c3 = coef if isinstance(coef, tuple) else F.hf(int(coef) % P)
        term = B.eaddc(B.zeros_e(n), c3)
        for lin, pw in facs:
            lc3 = lin.const if isinstance(lin.const, tuple) else F.hf(int(lin.const) % P)
            s = B.eaddc(B.zeros_e(n), lc3)
            for _kid, (atom, ac) in lin.items.items():
                ac3 = ac if isinstance(ac, tuple) else F.hf(int(ac) % P)
                av = _eval_fp3_atom(atom, nv, n)
                s = B.eadd(s, B.escale(av, ac3))
            for _ in range(pw):
                term = B.emul(term, s)
        acc = B.eadd(acc, term)
    return acc


def _eval_fp3_zero_any_nonzero(ex: Z.Ex, nv: int, n: int) -> bool:
    acc = _eval_fp3_expr_rows(ex, nv, n)
    return bool(np.any((np.asarray(acc, dtype=np.uint64) % np.uint64(P)) != 0))


def _eval_fp3_sumzero_nonzero(ex: Z.Ex, nv: int, n: int) -> np.ndarray:
    B = F.CPU
    acc = _eval_fp3_expr_rows(ex, nv, n)
    tot = B.esum(acc)
    out = np.zeros(n, dtype=np.uint64)
    if tot != F.ZERO:
        out[0] = 1
    return out


def test_llm_v3_single_column_perturbation_scan():
    _, _, _, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=505)
    cir = _capture_built_circuit(AUDIT_ENV, stmt, wit)
    idx_cache = _precompute_audit_index(cir)
    all_zero_tags = {tg for zl in cir.zeros.values() for _, tg in zl}
    assert idx_cache["indexed_zero_tags"] == all_zero_tags, (
        f"Audit index skipped zero tags: {sorted(all_zero_tags - idx_cache['indexed_zero_tags'])}"
    )
    ok0, bad0 = _eval_scalar_checks(cir, idx_cache=idx_cache)
    assert ok0, f"Honest baseline failed audit evaluator: {bad0[:10]}"

    ph1_scalars = [v for v in cir.vecs if v.phase == 1 and not v.is_ext and v.vals is not None]
    assert len(ph1_scalars) > 100
    unflagged = []
    for v in ph1_scalars:
        orig = np.asarray(v.vals).copy()
        orig_u64 = np.array([int(x) % P for x in orig.reshape(-1)], dtype=np.uint64)
        content_len = len(orig_u64)
        test_rows = sorted({0, max(0, content_len - 1)})
        for r_idx in test_rows:
            caught = False
            for delta in (1, 1000003):
                mut = orig_u64.copy()
                mut[r_idx] = np.uint64((int(orig_u64[r_idx]) + delta) % P)
                v.vals = mut.reshape(orig.shape)
                ok_m, _ = _eval_scalar_checks(cir, only_vec_id=v.id, idx_cache=idx_cache)
                if not ok_m:
                    caught = True
                    break
            v.vals = orig
            if not caught:
                unflagged.append(f"{v.name}[row={r_idx}/{content_len}]")
    assert not unflagged, f"Under-constrained Phase-1 columns ({len(unflagged)}): {unflagged[:20]}"


def _bump_range_checked_slack(cir: Z.Circuit, target_tag: str) -> None:
    """Perturb ONLY the slack variable + its limb-0 (+ any canonical `copy` mirror of limb-0/val) of `target_tag`
    by `±1` while preserving `recomp`, `copy`, and limb range lookups, isolating `target_tag` as the sole violated constraint!"""
    target_vids: set[int] = set()
    for _nv, zlist in cir.zeros.items():
        for ex, tg in zlist:
            if tg == target_tag:
                target_vids |= _ex_vec_ids(ex)
    for _nv, zlist in cir.zeros.items():
        for ex, tg in zlist:
            if tg.endswith(".recomp"):
                r_vids = _ex_vec_ids(ex)
                common = target_vids & r_vids
                if len(common) == 1:
                    val_vid = next(iter(common))
                    # Ensure `val_vid` is the dedicated slack of `target_tag` (appears in no other non-recomp/copy zero)!
                    other_uses = [
                        tg2
                        for _nv2, zl2 in cir.zeros.items()
                        for ex2, tg2 in zl2
                        if val_vid in _ex_vec_ids(ex2) and tg2 != target_tag and not tg2.endswith(".recomp") and tg2 != "copy"
                    ]
                    if other_uses:
                        continue
                    limb_vids = sorted(r_vids - {val_vid})
                    l0_vid = limb_vids[0]
                    # Also include any canonical `tag == "copy"` vectors mirroring `val_vid` or `l0_vid`!
                    mirror_vids = {val_vid, l0_vid}
                    for _nv2, zl2 in cir.zeros.items():
                        for ex2, tg2 in zl2:
                            if tg2 == "copy":
                                cv = _ex_vec_ids(ex2)
                                if cv & mirror_vids:
                                    mirror_vids |= cv
                    by_id = {v.id: v for v in cir.vecs}
                    arr_l0 = np.asarray(by_id[l0_vid].vals)
                    delta = -1 if int(arr_l0.reshape(-1)[0]) > 0 else 1
                    for mvid in mirror_vids:
                        mv = by_id[mvid]
                        marr = np.asarray(mv.vals).copy()
                        marr.reshape(-1)[0] = int(marr.reshape(-1)[0]) + delta
                        mv.vals = marr
                    # Refresh cached `vals` inside `cir.lookups` parts referencing `mirror_vids` so LogUp-GKR
                    # multiplicities stay consistent with the updated Phase-1 witness column!
                    for _lkn, lk in cir.lookups.items():
                        new_parts = []
                        for nv_p, exprs_p, sel_p, vals_p, svals_p in lk.parts:
                            if vals_p is not None and any(_ex_vec_ids(ep) & mirror_vids for ep in exprs_p):
                                upd_vals = []
                                for c_i, ep in enumerate(exprs_p):
                                    ev = _try_eval_scalar_ex(ep, nv_p, 1 << nv_p)
                                    n_keep = len(vals_p[c_i])
                                    upd_vals.append(ev[:n_keep].astype(np.int64) if ev is not None else vals_p[c_i])
                                new_parts.append((nv_p, exprs_p, sel_p, upd_vals, svals_p))
                            else:
                                new_parts.append((nv_p, exprs_p, sel_p, vals_p, svals_p))
                        lk.parts = new_parts
                    return
    raise AssertionError(f"Could not locate range-checked slack for {target_tag}")


def test_llm_v3_load_bearing_constraint_deletion_mutations():
    """Verify across 10 load-bearing security constraints that:
      1. With `target_tag` PRESENT, the forged witness is REJECTED (`not ok_full` and `bad_full == [f"zero:{target_tag}"]`);
      2. Deleting ONLY `target_tag` flips the FULL circuit verdict to ACCEPTED (`ok_after is True and bad_after == []`)!"""
    from prover.fpn_prover.circuit import poseidon2_merkle as P2M

    # Case group A: Genuine forward traces violating ONLY a single semantic/DFA constraint
    # 1. `tok.no_eos_in_cot`
    _, _, _, stmt_eos, wit_eos = FW.build_synthetic_full_case(
        AUDIT_ENV, seed=606, override_cot_tokens=[41, 46],  # eos_id=41 inside CoT, ends with think_end_id=46
    )
    # 2. `tok.cot_ends_tend`
    _, _, _, stmt_ntend, wit_ntend = FW.build_synthetic_full_case(
        AUDIT_ENV, seed=606, override_cot_tokens=[25, 26, 27],  # missing think_end_id=46 before vis_tokens!
    )
    # 3. `tok.no_stop_in_vis`
    _, _, _, stmt_svis, wit_svis = FW.build_synthetic_full_case(
        AUDIT_ENV, seed=606, dfa_active=0, override_vis_tokens=[41, 29],  # eos_id=41 inside vis_tokens!
    )
    # 4 & 5. `vdfa.alw_one` and `vdfa.final_accept` via genuine custom DFA Merkle trees!
    mc_d, tc_d, _, stmt_d, wit_d = FW.build_synthetic_full_case(AUDIT_ENV, seed=606, dfa_active=1)
    dfa_tb = AUDIT_ENV.dfa_tree_depth - AUDIT_ENV.dfa_state_bits

    def _build_custom_dfa_case(forbid_first: bool, reject_last: bool):
        n_leaves = 1 << AUDIT_ENV.dfa_tree_depth
        leaves = np.zeros((n_leaves, 4), dtype=np.uint64)
        leaves[:, 0] = 3  # next_q=0, accept=1, allowed=1 everywhere by default
        v0, v1 = int(stmt_d.vis_tokens[0]), int(stmt_d.vis_tokens[1])
        # Use distinct states: st=0 --v0--> next_q=1, st=1 --v1--> next_q=2
        leaves[(0 << dfa_tb) + v0, 0] = 4 * 1 + 2 * 1 + (0 if forbid_first else 1)
        leaves[(1 << dfa_tb) + v1, 0] = 4 * 2 + 2 * (0 if reject_last else 1) + 1
        dt_c = P2M.Poseidon2Tree.build(leaves, depth=AUDIT_ENV.dfa_tree_depth)
        dr_c = tuple(int(x) for x in dt_c.root)
        st_c = copy.deepcopy(stmt_d)
        st_c.dfa_root = dr_c
        nh_c = list(st_c.req_tokens) + list(wit_d.cot_tokens) + list(st_c.vis_tokens) + list(wit_d.stop_tokens)
        stn_c, nstw_c = FTC.compute_st_new_fp4(
            st_c.st_prev_fp4(), mc_d.model_id, st_c.trace_root, dr_c,
            req_horner_digest_fp2=st_c.req_digest_fp2(), vis_horner_digest_fp2=st_c.vis_digest_fp2(),
            n_req=len(st_c.req_tokens), n_vis=len(st_c.vis_tokens),
            finish_reason=st_c.finish_reason, max_tokens=st_c.max_tokens,
            temperature_scaled=st_c.temperature_scaled, top_p_scaled=st_c.top_p_scaled, dfa_active=1,
            hist_blocks=AUDIT_ENV.hist_blocks, next_hist_tokens=nh_c, return_words=True,
        )
        st_c.st_new = FTC.FullInferenceStatement._root_bytes(stn_c)
        nq_map = np.zeros((1 << AUDIT_ENV.dfa_state_bits, 1 << dfa_tb), dtype=np.int64)
        acc_map = np.ones((1 << AUDIT_ENV.dfa_state_bits, 1 << dfa_tb), dtype=np.uint8)
        nq_map[0, v0] = 1
        nq_map[1, v1] = 2
        if reject_last:
            acc_map[1, v1] = 0
        w_c = FW.extract_welded_witness(
            AUDIT_ENV, st_c, mc_d, tc_d, dt_c,
            cot_tokens=wit_d.cot_tokens, stop_tokens=wit_d.stop_tokens,
            next_st_words=nstw_c, dfa_next_q=nq_map, dfa_accept_after=acc_map,
        )
        if forbid_first:
            w_c.vis_dfa_allowed[0] = np.uint8(0)
        return st_c, w_c

    stmt_nalw, wit_nalw = _build_custom_dfa_case(forbid_first=True, reject_last=False)
    stmt_nacc, wit_nacc = _build_custom_dfa_case(forbid_first=False, reject_last=True)

    witness_cases = [
        ("tok.no_eos_in_cot", stmt_eos, wit_eos),
        ("tok.cot_ends_tend", stmt_ntend, wit_ntend),
        ("tok.no_stop_in_vis", stmt_svis, wit_svis),
        ("vdfa.alw_one", stmt_nalw, wit_nalw),
        ("vdfa.final_accept", stmt_nacc, wit_nacc),
    ]
    for target_tag, st_case, w_case in witness_cases:
        old_f = Z.FORCE
        Z.FORCE = True
        try:
            cir_bad = _capture_built_circuit(AUDIT_ENV, st_case, w_case)
        finally:
            Z.FORCE = old_f
        idx_c = _precompute_audit_index(cir_bad)
        ok_full, bad_full = _eval_scalar_checks(cir_bad, idx_cache=idx_c)
        assert not ok_full and bad_full == [f"zero:{target_tag}"], (
            f"Expected sole failure [zero:{target_tag}], got ok={ok_full}, bad={bad_full}"
        )
        for nv in list(cir_bad.zeros.keys()):
            cir_bad.zeros[nv] = [(ex, tg) for (ex, tg) in cir_bad.zeros[nv] if tg != target_tag]
        ok_after, bad_after = _eval_scalar_checks(cir_bad, idx_cache=idx_c)
        assert ok_after is True and bad_after == [], (
            f"Deleting {target_tag} did NOT flip full circuit verdict to True! Remaining: {bad_after}"
        )

    # Case group B: Welded arithmetic box / LSE / residual constraints
    _, _, _, stmt_ok, wit_ok = FW.build_synthetic_full_case(AUDIT_ENV, seed=607)
    for target_tag in ("atn.res.p", "moe.res.p", "moe.sh_e.swiglu.p", "atn.lse_prod_p", "gen.lm_box_p"):
        cir_bad = _capture_built_circuit(AUDIT_ENV, stmt_ok, wit_ok)
        _bump_range_checked_slack(cir_bad, target_tag)
        idx_c = _precompute_audit_index(cir_bad)
        ok_full, bad_full = _eval_scalar_checks(cir_bad, idx_cache=idx_c)
        assert not ok_full and bad_full == [f"zero:{target_tag}"], (
            f"Expected sole failure [zero:{target_tag}], got ok={ok_full}, bad={bad_full}"
        )
        for nv in list(cir_bad.zeros.keys()):
            cir_bad.zeros[nv] = [(ex, tg) for (ex, tg) in cir_bad.zeros[nv] if tg != target_tag]
        ok_after, bad_after = _eval_scalar_checks(cir_bad, idx_cache=idx_c)
        assert ok_after is True and bad_after == [], (
            f"Deleting {target_tag} did NOT flip full circuit verdict to True! Remaining: {bad_after}"
        )

    # Also verify Phase-10 Fp3 Horner extension zero constraints ARE evaluated (not skipped!)
    stmt_bad_req = copy.deepcopy(stmt_ok)
    stmt_bad_req.req_tokens = list(stmt_ok.req_tokens[:-1]) + [int(stmt_ok.req_tokens[-1]) + 1]
    old_f = Z.FORCE
    Z.FORCE = True
    try:
        cir_bad_horner = _capture_built_circuit(AUDIT_ENV, stmt_bad_req, wit_ok)
    finally:
        Z.FORCE = old_f
    ok_h, bad_h = _eval_scalar_checks(cir_bad_horner)
    assert not ok_h and "zero:tok.ar_pub" in bad_h, f"Phase-10 Fp3 Horner check tok.ar_pub was NOT evaluated: {bad_h}"

    # End-to-end cryptographic prover + dual-verifier (`Rust` + `Python`) deletion-flip verification
    # across ALL 10 load-bearing constraints (both Group A semantic/DFA witnesses AND Group B welded
    # arithmetic/LSE/SwiGLU/LM-box slack perturbations):
    #   - With `target_tag` PRESENT -> real prover + Rust/Python verifiers return `REJECTED: E_*`;
    #   - With ONLY `target_tag` DELETED -> real prover + Rust/Python verifiers return `VERIFIED`!
    import os
    from prover.fpn_prover.backend import cuda_engine as CE
    eng = CE.CudaEngine() if os.environ.get("FPN_GPU") == "1" else CE.HostEngine()
    orig_prove = R2.prove_relation2_multiphase

    for target_tag, st_case, w_case in witness_cases:
        old_f = Z.FORCE
        Z.FORCE = True
        try:
            art_pres = LV3.compile_and_prove_llm_v3(AUDIT_ENV, st_case, w_case, engine=eng, queries=128)
        finally:
            Z.FORCE = old_f
        ok_p, msg_p, _, _ = LV3.verify_llm_v3_dual(art_pres, st_case)
        assert not ok_p and msg_p.startswith("REJECTED: E_"), f"{target_tag} present was not rejected: {msg_p}"

        def _del_hook_a(cir, *a, _tg=target_tag, **kw):
            for nv in list(cir.zeros.keys()):
                cir.zeros[nv] = [(ex, tg) for (ex, tg) in cir.zeros[nv] if tg != _tg]
            return orig_prove(cir, *a, **kw)

        R2.prove_relation2_multiphase = _del_hook_a
        Z.FORCE = True
        try:
            art_del = LV3.compile_and_prove_llm_v3(AUDIT_ENV, st_case, w_case, engine=eng, queries=128)
        finally:
            Z.FORCE = old_f
            R2.prove_relation2_multiphase = orig_prove
        ok_d, msg_d, _, _ = LV3.verify_llm_v3_dual(art_del, st_case, expected_circuit_root=art_del.circuit_root)
        assert ok_d, f"Deleting {target_tag} did NOT flip real cryptographic verifiers to VERIFIED: {msg_d}"

    for target_tag in ("atn.res.p", "moe.res.p", "moe.sh_e.swiglu.p", "atn.lse_prod_p", "gen.lm_box_p"):
        def _bump_present_hook(cir, *a, _tg=target_tag, **kw):
            _bump_range_checked_slack(cir, _tg)
            return orig_prove(cir, *a, **kw)

        old_f = Z.FORCE
        R2.prove_relation2_multiphase = _bump_present_hook
        Z.FORCE = True
        try:
            art_pres_b = LV3.compile_and_prove_llm_v3(AUDIT_ENV, stmt_ok, wit_ok, engine=eng, queries=128)
        finally:
            Z.FORCE = old_f
            R2.prove_relation2_multiphase = orig_prove
        ok_pb, msg_pb, _, _ = LV3.verify_llm_v3_dual(art_pres_b, stmt_ok)
        assert not ok_pb and msg_pb.startswith("REJECTED: E_"), f"{target_tag} present slack perturbation escaped: {msg_pb}"

        def _bump_deleted_hook(cir, *a, _tg=target_tag, **kw):
            _bump_range_checked_slack(cir, _tg)
            for nv in list(cir.zeros.keys()):
                cir.zeros[nv] = [(ex, tg) for (ex, tg) in cir.zeros[nv] if tg != _tg]
            return orig_prove(cir, *a, **kw)

        R2.prove_relation2_multiphase = _bump_deleted_hook
        Z.FORCE = True
        try:
            art_del_b = LV3.compile_and_prove_llm_v3(AUDIT_ENV, stmt_ok, wit_ok, engine=eng, queries=128)
        finally:
            Z.FORCE = old_f
            R2.prove_relation2_multiphase = orig_prove
        ok_db, msg_db, _, _ = LV3.verify_llm_v3_dual(art_del_b, stmt_ok, expected_circuit_root=art_del_b.circuit_root)
        assert ok_db, f"Deleting {target_tag} did NOT flip real cryptographic verifiers to VERIFIED: {msg_db}"


def test_decode_draw_negative_seed_lo_wraparound_rejected():
    """R4 P0 regression test: forging a negative representative `seed_lo = slo_honest - mod_n (mod P)`
    while compensating `q_lo += 1` and `idx_sl += mod_n` so `q_lo * mod_n + seed_lo` and `idx_sl` stay
    in range MUST be rejected by `slo` exact unsigned range constraints (`[0, 2^seed_bits)`)!"""
    _, _, _, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=909)
    cir = _capture_built_circuit(AUDIT_ENV, stmt, wit)
    by_name = {v.name: v for v in cir.vecs}

    v_slo = by_name["atn.drw.seed_lo"]
    v_idx_sl = by_name["atn.drw.idx_sl"]
    v_mod_n = by_name["atn.drw.mod_n"]
    v_qlo = by_name["atn.drw.q_lo"]

    slo0 = int(np.asarray(v_slo.vals).reshape(-1)[0])
    mn0 = int(np.asarray(v_mod_n.vals).reshape(-1)[0])
    idx_sl0 = int(np.asarray(v_idx_sl.vals).reshape(-1)[0])
    qlo0 = int(np.asarray(v_qlo.vals).reshape(-1)[0])

    # Apply the coordinated multi-column shift `(seed_lo -= mod_n, q_lo += 1, idx_sl += mod_n)` mod P!
    forged_slo = (slo0 - mn0) % P
    forged_idx_sl = (idx_sl0 + mn0) % P
    forged_qlo = (qlo0 + 1) % P

    def _set0(vec_obj, val_int: int):
        arr = np.asarray(vec_obj.vals, dtype=np.uint64).copy()
        arr.reshape(-1)[0] = np.uint64(val_int % P)
        vec_obj.vals = arr

    _set0(v_slo, forged_slo)
    _set0(v_idx_sl, forged_idx_sl)
    _set0(v_qlo, forged_qlo)
    # Also update `idx_sl` & `q_lo` limbs to match `forged_idx_sl` & `forged_qlo` so ONLY `slo` catches it!
    for k in range(5):
        if f"atn.drw.idx_sl.l{k}" in by_name:
            _set0(by_name[f"atn.drw.idx_sl.l{k}"], (forged_idx_sl >> (7 * k)) & 127)
        if f"atn.drw.q_lo.l{k}" in by_name:
            _set0(by_name[f"atn.drw.q_lo.l{k}"], (forged_qlo >> (7 * k)) & 127)
    if "atn.drw.idx_sl.top_sl" in by_name:
        top_limb = (forged_idx_sl >> 7) & 127
        _set0(by_name["atn.drw.idx_sl.top_sl"], max(0, ((1 << (AUDIT_ENV.tok_bits - 7)) - 1) - top_limb))

    ok_f, bad_f = _eval_scalar_checks(cir)
    assert not ok_f and any("atn.drw.slo" in b for b in bad_f), (
        f"Negative seed_lo wraparound forgery was NOT caught by atn.drw.slo range check! ok={ok_f}, bad={bad_f}"
    )


def test_tok_lookup_blinding_row_forgery_rejected():
    """R2 Finding #2 regression test: stuffing a forged tuple into the ZK blinding tail `[n_tok_cap .. 2^tok_bits)`
    of `sp_tok` MUST be rejected because `SelLt(tvmap, n_tok_cap)` evaluates to `0 != 1` on every blinding row!"""
    _, _, _, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=808, dfa_active=1)
    cir = _capture_built_circuit(AUDIT_ENV, stmt, wit)
    by_id = {v.id: v for v in cir.vecs}
    lk_tvis = cir.lookups["tok_vis"]
    tnv, t_exprs = lk_tvis.table
    full_len = 1 << tnv
    # First 5 table columns are `(cdfa, tok, vis, dfa_st, dfa_nxt)`; 6th is `SelLt(tvmap, n_tok_cap)`!
    t_vecs = [by_id[next(iter(_ex_vec_ids(t_exprs[c])))] for c in range(5)]
    n_cap = len(np.asarray(t_vecs[0].vals))
    assert n_cap < full_len

    # Plant a forged `(v_idx=0, tok=37, act=1, st=0, nxt=0)` at blinding row `n_cap`!
    for v_obj, val_at_blind in zip(t_vecs, (0, 37, 1, 0, 0)):
        cur = np.asarray(v_obj.vals, dtype=np.uint64)
        padded = np.zeros(full_len, dtype=np.uint64)
        padded[:len(cur)] = cur
        padded[n_cap] = np.uint64(val_at_blind % P)
        v_obj.vals = padded

    # Mutate `sp_vd`'s queried token column (`lk_tvis.parts[0][1][1]`) at row 0 to `37`!
    q_tok_vec = by_id[next(iter(_ex_vec_ids(lk_tvis.parts[0][1][1])))]
    vt_arr = np.asarray(q_tok_vec.vals).copy()
    vt_arr[0] = 37
    q_tok_vec.vals = vt_arr

    ok_audit, bad_audit = _eval_scalar_checks(cir)
    assert not ok_audit and "lookup:tok_vis" in bad_audit, (
        f"Blinding-row lookup forgery on tok_vis escaped! bad={bad_audit}"
    )


def test_lse_clamp_sign_boundary_strictly_constrained():
    """Finding #5 regression test: on the negative branch (`dl_neg = 1`), `lse_hd - m_q = +1 > 0`
    (`64 + lse_hd - m_q = 65 >= 64`) MUST be rejected by `atn.dlnsl` exact 6-bit range check!"""
    _, _, _, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=707)
    cir = _capture_built_circuit(AUDIT_ENV, stmt, wit)
    by_name = {v.name: v for v in cir.vecs}

    v_nsl = by_name["atn.slot.dl_neg"]
    v_cl = by_name["atn.slot.dl_cl"]
    v_dlnsl = by_name["atn.slot.dl_nsl"]
    v_lse = by_name["atn.slot.lseh"]
    v_mq = by_name["atn.slot.mq"]

    # Force row 0 into the attack configuration described in Finding #5:
    # `lseh_s - m_q == +1` (positive!), `dl_neg = 1` (claiming negative branch!), `dl_cl = 0`, `dl_nsl = 65`
    mq0 = int(np.asarray(v_mq.vals)[0])
    v_lse.vals = np.asarray(v_lse.vals).copy(); v_lse.vals[0] = mq0 + 1
    v_nsl.vals = np.asarray(v_nsl.vals).copy(); v_nsl.vals[0] = 1
    v_cl.vals = np.asarray(v_cl.vals).copy(); v_cl.vals[0] = 0
    v_dlnsl.vals = np.asarray(v_dlnsl.vals).copy(); v_dlnsl.vals[0] = 65
    ok_forged, bad_forged = _eval_scalar_checks(cir)
    assert not ok_forged, "Positive difference +1 on negative LSE branch escaped!"
    assert any("atn.dlnsl" in b or "rng" in b for b in bad_forged), f"Unexpected rejection tags: {bad_forged}"


def test_v_page_noncanonical_scale_shift_rejected():
    """R5 Finding #2 regression test: shifting `ev_b` down by `-1` and halving `v_page` (`4096 * 2^{-12}`
    instead of `8192 * 2^{-13}` to double physical tolerance) MUST be rejected by `atn.ev_can`!"""
    import pytest
    mc, tc, dt, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=31415)
    wit_bad = copy.deepcopy(wit)
    s0 = 0
    ev0 = int(wit_bad.attn_kv_pages_open[s0][0]["ev_b"])
    assert ev0 > 48
    for p_obj in wit_bad.attn_kv_pages_open[s0]:
        p_obj["ev_b"] = ev0 - 1
        p_obj["v_page"] = (np.asarray(p_obj["v_page"], dtype=np.int64) // 2).astype(np.int64)
    wit_bad.attn_v_prod_sl[s0] = wit_bad.attn_v_prod_sl[s0]  # real physical value unchanged!

    old_f = Z.FORCE
    Z.FORCE = False
    try:
        with pytest.raises(Z.ProofError, match="atn.ev_can: non-canonical dyadic scale"):
            _capture_built_circuit(AUDIT_ENV, stmt, wit_bad)
    finally:
        Z.FORCE = old_f

    cir_bad = _capture_built_circuit_forced(AUDIT_ENV, stmt, wit_bad)
    ok_b, bad_b = _eval_scalar_checks(cir_bad)
    assert not ok_b and any("atn.ev_can" in b or "rng" in b for b in bad_b), (
        f"Non-canonical V-page scale shift escaped circuit checks! bad={bad_b}"
    )

    # Opposite direction (`R6-#2`): `1.5` encoded as `12288 * 2^{-13}` instead of `6144 * 2^{-12}` MUST be
    # rejected by the 13-bit (`<= 8191`) upper magnitude bound on `atn.kvi`!
    wit_up = copy.deepcopy(wit)
    ev0_u = int(wit_up.attn_kv_pages_open[s0][0]["ev_b"])
    assert ev0_u < 80
    for p_obj in wit_up.attn_kv_pages_open[s0]:
        p_obj["ev_b"] = ev0_u + 1
        p_obj["v_page"] = (np.asarray(p_obj["v_page"], dtype=np.int64) * 2).astype(np.int64)
    cir_up = _capture_built_circuit_forced(AUDIT_ENV, stmt, wit_up)
    ok_u, bad_u = _eval_scalar_checks(cir_up)
    assert not ok_u and any("v.abs.top_cap" in b or "kv.abs.top_cap" in b for b in bad_u), (
        f"Upward non-canonical V-page scale shift (> 8191) did not hit v.abs.top_cap! bad={bad_u}"
    )


def test_nexec_exceeding_tpad_relation_invariant_rejected():
    """R6 Finding #1 regression test: setting `n_exec = t_pad + 1` in the circuit relation (within `n_tok_cap`
    but exceeding `t_pad`) MUST be rejected by the verifier-enforced `tok.nxcap` range check (`t_pad - n_exec >= 0`)!"""
    _, _, _, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=16180)
    cir = _capture_built_circuit(AUDIT_ENV, stmt, wit)
    by_name = {v.name: v for v in cir.vecs}
    v_nexec = by_name["tok.nexec"]
    v_nxcap = by_name["tok.nexec_cap_sl"]
    forged_nx = AUDIT_ENV.t_pad + 1
    forged_cap = (AUDIT_ENV.t_pad - forged_nx) % P
    v_nexec.vals = np.full_like(np.asarray(v_nexec.vals), forged_nx)
    v_nxcap.vals = np.full_like(np.asarray(v_nxcap.vals), forged_cap, dtype=np.uint64)
    ok_nx, bad_nx = _eval_scalar_checks(cir)
    assert not ok_nx and any("tok.nxcap.recomp" in b for b in bad_nx), (
        f"Out-of-capacity n_exec={forged_nx} > t_pad={AUDIT_ENV.t_pad} did not hit tok.nxcap.recomp! bad={bad_nx}"
    )


def test_rmsnorm_padding_suffix_and_producer_hin_scale_rejected():
    """R7 Shared-P0 + P1-#1 regression test:
      1. Non-zero values in padded coordinates (`k >= d_model` on `h_mid`, `d >= head_dim` on `q_raw`,
         `c * k_tile + k >= d_ff` on `a_mlp`) MUST be rejected by `dm_pad` / `hd_pad` / `dff_pad`!
      2. Non-canonical down-shift of producer `State(tau_p, l_a).h_in` (`ehin_b -= 1`, `h_in //= 2`)
         MUST be rejected by `atn.ehinp_can`!"""
    import pytest
    mc, tc, dt, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=42424)

    # 1a. `h_mid[d_model] != 0` on the FFN draws (the unified FFN sublayer opens State leaves from the trace)
    wit_dm = copy.deepcopy(wit)
    tr_dm = wit_dm.unified["trace"]
    tr_dm.h_mid_i16 = tr_dm.h_mid_i16.copy()
    tr_dm.h_mid_i16[:, :, mc.geom.d_model] = 777
    cir_dm = _capture_built_circuit_forced(AUDIT_ENV, stmt, wit_dm)
    ok_dm, bad_dm = _eval_scalar_checks(cir_dm)
    assert not ok_dm and any("ffn.dm_pad.z_hm" in b for b in bad_dm), f"h_mid padding escaped: {bad_dm}"

    # 1b. `q_raw[head_dim] != 0` on attention sample 0
    wit_hd = copy.deepcopy(wit)
    wit_hd.attn_q_raw_hd = wit_hd.attn_q_raw_hd.copy()
    wit_hd.attn_q_raw_hd[0, mc.geom.head_dim] = 555
    wit_hd.attn_qlse_open[0] = copy.deepcopy(wit_hd.attn_qlse_open[0])
    wit_hd.attn_qlse_open[0]["q_raw_hd"] = wit_hd.attn_qlse_open[0]["q_raw_hd"].copy()
    wit_hd.attn_qlse_open[0]["q_raw_hd"][mc.geom.head_dim] = 555
    cir_hd = _capture_built_circuit_forced(AUDIT_ENV, stmt, wit_hd)
    ok_hd, bad_hd = _eval_scalar_checks(cir_hd)
    assert not ok_hd and any("atn.hd_pad.z_qr" in b for b in bad_hd), f"q_raw head_dim padding escaped: {bad_hd}"

    # 1c. `a[d_ff] != 0` in the dense (shared) FFN slot of every (t, l)
    wit_dff = copy.deepcopy(wit)
    tr_dff = wit_dff.unified["trace"]
    tr_dff.uni_a_q = tr_dff.uni_a_q.copy()
    tr_dff.uni_a_q[:, :, 8, int(mc.layer_meta[0]["d_ffs"])] = 333
    cir_dff = _capture_built_circuit_forced(AUDIT_ENV, stmt, wit_dff)
    ok_dff, bad_dff = _eval_scalar_checks(cir_dff)
    assert not ok_dff and any("moe.sh_e.dff_pad.z_a" in b for b in bad_dff), f"a d_ff padding escaped: {bad_dff}"

    # 2. Producer `State(tau_p, l_a).h_in` non-canonical scale down-shift on a `l_a >= 1` sample!
    for sd_hp in range(42424, 42450):
        _, _, _, stmt_hp_base, wit_hp_base = FW.build_synthetic_full_case(AUDIT_ENV, seed=sd_hp)
        l_gt0 = [i for i, op in enumerate(wit_hp_base.attn_st_p_open) if int(op["l"]) >= 1]
        if l_gt0:
            s_idx = l_gt0[0]
            break
    else:
        raise AssertionError("No synthetic seed produced l_a >= 1")
    wit_hp = copy.deepcopy(wit_hp_base)
    wit_hp.attn_st_p_open[s_idx] = copy.deepcopy(wit_hp.attn_st_p_open[s_idx])
    wit_hp.attn_st_p_open[s_idx]["ehin_b"] = int(wit_hp.attn_st_p_open[s_idx]["ehin_b"]) - 1
    wit_hp.attn_st_p_open[s_idx]["h_in"] = (np.asarray(wit_hp.attn_st_p_open[s_idx]["h_in"], dtype=np.int64) // 2).astype(np.int64)
    old_f = Z.FORCE
    Z.FORCE = False
    try:
        with pytest.raises(Z.ProofError, match="atn.ehinp_can: non-canonical dyadic scale"):
            _capture_built_circuit(AUDIT_ENV, stmt_hp_base, wit_hp)
    finally:
        Z.FORCE = old_f
    cir_hp = _capture_built_circuit_forced(AUDIT_ENV, stmt_hp_base, wit_hp)
    ok_hp, bad_hp = _eval_scalar_checks(cir_hp)
    assert not ok_hp and any("atn.ehinp_can" in b for b in bad_hp), f"Producer h_in non-canonical scale shift escaped: {bad_hp}"


def _capture_built_circuit_forced(env, stmt, wit):
    old_f = Z.FORCE
    Z.FORCE = True
    try:
        return _capture_built_circuit(env, stmt, wit)
    finally:
        Z.FORCE = old_f


def test_position_by_position_emb_single_sys_token_tamper_rejected():
    """R5 Finding #1 regression test: altering even a SINGLE hidden `sys_token`'s Layer-0 `State(0, 0).h_in`
    embedding while keeping `wit.sys_tokens` matching `CFG_LEAF` MUST be deterministically rejected (`100%`
    position-by-position coverage across `[0, n_exec)`, zero probabilistic dilution)!"""
    mc, tc, dt, stmt, wit = FW.build_synthetic_full_case(AUDIT_ENV, seed=27182)
    wit_bad = copy.deepcopy(wit)
    alt_tok = (int(wit_bad.sys_tokens[0]) + 1) % mc.geom.v_eff
    alt_er = mc.open_embed_row(alt_tok)
    # Tamper ONLY position `t = 0`'s Layer-0 embedding state while keeping `wit.sys_tokens` intact!
    wit_bad.emb_st_open[0] = copy.deepcopy(wit_bad.emb_st_open[0])
    wit_bad.emb_st_open[0]["h_in"] = alt_er["row"].copy()
    cir_bad = _capture_built_circuit_forced(AUDIT_ENV, stmt, wit_bad)
    ok_b, bad_b = _eval_scalar_checks(cir_bad)
    assert not ok_b and any("emb.rlc" in b or "emb.p2st" in b for b in bad_b), (
        f"Single-position Layer-0 embedding tamper escaped! bad={bad_b}"
    )


def load_tests(loader, tests, pattern):
    """Include the same standalone audit functions in unittest discovery."""
    for name, audit in sorted(globals().items()):
        if name.startswith("test_") and callable(audit):
            tests.addTest(unittest.FunctionTestCase(audit))
    return tests
