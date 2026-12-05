# SPDX-License-Identifier: Apache-2.0
"""JSON Schema -> Minimal Co-Accessible Byte DFA -> Poseidon2 `dfa_root` Compiler (`v3.0`, Zero Legacy Imports).

Both prover (`fpn_vllm_server` / `prover_daemon`) AND independent client verifier deterministically
compile any strict JSON Schema (`response_format={"type": "json_schema", ...}` or `tools` with
`strict: true`) + public tokenizer vocabulary into the **exact same** `dfa_root` (`4 x Goldilocks`
Poseidon2 Merkle root), with:
  * Exact product-automaton intersection across sibling keywords (`$ref`, `const`, `enum`, `anyOf`,
    AND structural `type` / `minItems` / `maxItems` / `minLength` / `maxLength` / `minimum` / `maximum`
    / `properties` / `required` / `additionalProperties`);
  * Zero dependence on private `eos_id` or `tool_end_id` (`dfa_root` depends ONLY on the public
    JSON Schema and public non-special token byte strings; when `dfa_active == 0`, `dfa_root` is `(0, 0, 0, 0)`!).
"""
from __future__ import annotations

import hashlib
import itertools
import json
import re
import urllib.parse
from collections import deque
from dataclasses import dataclass

import numpy as np

from ..circuit import poseidon2_merkle as P2M
from . import full_trace_commit as FTC

Q_MAX_DEFAULT = 255

META_KEYS = frozenset({"title", "description", "default", "$defs", "definitions", "$schema"})
STRUCTURAL_KEYS = frozenset({
    "type", "properties", "required", "additionalProperties",
    "items", "minItems", "maxItems",
    "minimum", "maximum", "minLength", "maxLength",
})
SUPPORTED_SCHEMA_KEYS = META_KEYS | STRUCTURAL_KEYS | frozenset({"$ref", "const", "enum", "anyOf"})

_DIGITS = b"0123456789"
_NONZERO = b"123456789"
_HEX_BYTES = b"0123456789abcdefABCDEF"
_SAFE_STR_BYTES = bytes(b for b in range(0x20, 0x7F) if b not in (0x22, 0x5C))
_ESC_BYTES = b'"\\/bfnrt'


class _NFA:
    def __init__(self):
        self.eps: list[list[int]] = []
        self.tr: list[list[tuple[bytes, int]]] = []

    def new_state(self) -> int:
        s = len(self.eps)
        self.eps.append([])
        self.tr.append([])
        return s

    def add_eps(self, u: int, v: int):
        self.eps[u].append(v)

    def add_bytes(self, u: int, bs: bytes, v: int):
        self.tr[u].append((bs, v))

    def lit(self, data: bytes) -> tuple[int, int]:
        s = self.new_state()
        cur = s
        for b in data:
            nxt = self.new_state()
            self.add_bytes(cur, bytes([b]), nxt)
            cur = nxt
        return s, cur

    def charset(self, allowed: bytes) -> tuple[int, int]:
        s, e = self.new_state(), self.new_state()
        self.add_bytes(s, allowed, e)
        return s, e

    def seq(self, parts: list[tuple[int, int]]) -> tuple[int, int]:
        if not parts:
            s = self.new_state()
            return s, s
        s0, cur_e = parts[0]
        for s_i, e_i in parts[1:]:
            self.add_eps(cur_e, s_i)
            cur_e = e_i
        return s0, cur_e

    def alt(self, branches: list[tuple[int, int]]) -> tuple[int, int]:
        if len(branches) == 1:
            return branches[0]
        s, e = self.new_state(), self.new_state()
        for bs, be in branches:
            self.add_eps(s, bs)
            self.add_eps(be, e)
        return s, e

    def opt(self, frag: tuple[int, int]) -> tuple[int, int]:
        s, e = self.new_state(), self.new_state()
        self.add_eps(s, frag[0])
        self.add_eps(s, e)
        self.add_eps(frag[1], e)
        return s, e

    def star(self, frag: tuple[int, int]) -> tuple[int, int]:
        s, e = self.new_state(), self.new_state()
        self.add_eps(s, frag[0])
        self.add_eps(s, e)
        self.add_eps(frag[1], frag[0])
        self.add_eps(frag[1], e)
        return s, e

    def plus(self, frag: tuple[int, int]) -> tuple[int, int]:
        s, e = self.new_state(), self.new_state()
        self.add_eps(s, frag[0])
        self.add_eps(frag[1], frag[0])
        self.add_eps(frag[1], e)
        return s, e

    def from_dfa(self, dfa: "SchemaDFA") -> tuple[int, int]:
        s_map = [self.new_state() for _ in range(dfa.n_states)]
        e_end = self.new_state()
        for u in range(dfa.n_states):
            by_tgt: dict[int, bytearray] = {}
            for b in range(256):
                v = int(dfa.trans[u, b])
                if v >= 0:
                    by_tgt.setdefault(v, bytearray()).append(b)
            for v, bs in by_tgt.items():
                self.add_bytes(s_map[u], bytes(bs), s_map[v])
            if u in dfa.accept:
                self.add_eps(s_map[u], e_end)
        return s_map[0], e_end


@dataclass
class SchemaDFA:
    n_states: int
    trans: np.ndarray        # (n_states, 256) int16, -1 = dead
    accept: frozenset[int]
    schema_sha256: str

    def step_bytes(self, q: int, data: bytes) -> int:
        cur = int(q)
        tr = self.trans
        for b in data:
            if cur < 0:
                return -1
            cur = int(tr[cur, b])
        return cur

    def accepts_bytes(self, data: bytes) -> bool:
        return self.step_bytes(0, data) in self.accept

    def compile_token_masks(
        self,
        token_bytes: list[bytes | None],
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Return `(next_q[Q, V] int16, allowed[Q, V] bool, accept_after[Q, V] bool)`
        strictly from `(self, token_bytes)` with ZERO private stop-token inputs!"""
        V = len(token_bytes)
        Q = self.n_states
        next_q = np.full((Q, V), -1, dtype=np.int16)
        by_len: dict[int, list[int]] = {}
        for tid, tb in enumerate(token_bytes):
            if tb is None:
                continue
            by_len.setdefault(len(tb), []).append(tid)
        if 0 in by_len:
            idxs0 = np.asarray(by_len.pop(0), dtype=np.int64)
            next_q[:Q, idxs0] = np.arange(Q, dtype=np.int16)[:, None]
        tr = self.trans
        q_init = np.arange(Q, dtype=np.int16)[:, None]
        for ln, tids in by_len.items():
            t_arr = np.asarray(tids, dtype=np.int64)
            b_mat = np.frombuffer(b"".join(token_bytes[i] for i in tids), dtype=np.uint8).reshape(len(tids), ln)
            cur = np.broadcast_to(q_init, (Q, len(tids))).copy()
            for j in range(ln):
                bj = b_mat[:, j][None, :]
                valid = cur >= 0
                nxt = tr[np.maximum(cur, 0), bj]
                cur = np.where(valid, nxt, np.int16(-1))
            next_q[:Q, t_arr] = cur
        allowed = next_q >= 0
        acc_lut = np.zeros(Q + 1, dtype=bool)
        for q_acc in self.accept:
            acc_lut[int(q_acc)] = True
        acc_after = allowed & acc_lut[np.maximum(next_q, 0)]
        return next_q, allowed, acc_after


def _minimize_raw_dfa(raw_trans: list[list[int]], raw_acc: set[int], q_max: int, digest: str) -> SchemaDFA:
    if not raw_acc:
        raise ValueError("schema language is empty")
    rev = [[] for _ in range(len(raw_trans))]
    for u, row in enumerate(raw_trans):
        for v in set(row):
            if v >= 0:
                rev[v].append(u)
    coacc = set(raw_acc)
    dq = deque(raw_acc)
    while dq:
        v = dq.popleft()
        for u in rev[v]:
            if u not in coacc:
                coacc.add(u)
                dq.append(u)
    if 0 not in coacc:
        raise ValueError("schema start state cannot reach accepting state")

    live = sorted(coacc)
    lmap = {old: idx for idx, old in enumerate(live)}
    nl = len(live)
    tr_l = np.full((nl, 256), -1, dtype=np.int32)
    for idx, old in enumerate(live):
        for b, tgt in enumerate(raw_trans[old]):
            if tgt in lmap:
                tr_l[idx, b] = lmap[tgt]
    acc_l = frozenset(lmap[old] for old in raw_acc if old in lmap)
    non_acc_l = frozenset(set(range(nl)) - acc_l)
    parts_min = [p for p in (acc_l, non_acc_l) if p]
    changed = True
    while changed:
        changed = False
        cls_of = {s: ci for ci, grp in enumerate(parts_min) for s in grp}
        new_parts = []
        for grp in parts_min:
            if len(grp) <= 1:
                new_parts.append(grp)
                continue
            sigs: dict[tuple, list[int]] = {}
            for s in grp:
                sig = tuple(cls_of[int(tr_l[s, b])] if tr_l[s, b] >= 0 else -1 for b in range(256))
                sigs.setdefault(sig, []).append(s)
            if len(sigs) > 1:
                changed = True
            for sub in sigs.values():
                new_parts.append(frozenset(sub))
        parts_min = new_parts

    cls_of = {}
    reps = []
    for ci, grp in enumerate(parts_min):
        rep = min(grp)
        reps.append(rep)
        for s in grp:
            cls_of[s] = ci
    c0 = cls_of[0]
    order = [c0]
    seen_c = {c0}
    dq = deque([c0])
    while dq:
        ci = dq.popleft()
        rep = reps[ci]
        for b in range(256):
            t = int(tr_l[rep, b])
            if t >= 0:
                cj = cls_of[t]
                if cj not in seen_c:
                    seen_c.add(cj)
                    order.append(cj)
                    dq.append(cj)
    if len(order) > q_max:
        raise ValueError(f"minimized schema DFA has {len(order)} states > q_max={q_max}")
    remap_c = {ci: new_i for new_i, ci in enumerate(order)}
    n_final = len(order)
    final_tr = np.full((n_final, 256), -1, dtype=np.int16)
    for new_i, ci in enumerate(order):
        rep = reps[ci]
        for b in range(256):
            t = int(tr_l[rep, b])
            if t >= 0:
                final_tr[new_i, b] = remap_c[cls_of[t]]
    final_acc = frozenset(remap_c[ci] for ci in order if reps[ci] in acc_l)
    return SchemaDFA(n_states=n_final, trans=final_tr, accept=final_acc, schema_sha256=digest)


def _nfa_to_dfa(nfa: _NFA, s_nfa: int, e_nfa: int, q_max: int, digest: str = "") -> SchemaDFA:
    n_nfa = len(nfa.eps)
    eclose = []
    for i in range(n_nfa):
        seen = {i}
        dq = deque([i])
        while dq:
            u = dq.popleft()
            for v in nfa.eps[u]:
                if v not in seen:
                    seen.add(v)
                    dq.append(v)
        eclose.append(frozenset(seen))

    start_set = eclose[s_nfa]
    state_map = {start_set: 0}
    states_list = [start_set]
    raw_trans = []
    dq = deque([0])
    while dq:
        qi = dq.popleft()
        cur_set = states_list[qi]
        if len(states_list) > 8 * q_max + 512:
            raise ValueError(f"unminimized DFA exceeded cap ({len(states_list)})")
        by_byte: dict[int, set[int]] = {}
        for u in cur_set:
            for bs, v in nfa.tr[u]:
                ec = eclose[v]
                for b in bs:
                    by_byte.setdefault(b, set()).update(ec)
        row = [-1] * 256
        for b, tgt in by_byte.items():
            fz = frozenset(tgt)
            ti = state_map.get(fz)
            if ti is None:
                ti = len(states_list)
                state_map[fz] = ti
                states_list.append(fz)
                dq.append(ti)
            row[b] = ti
        raw_trans.append(row)

    raw_acc = {i for i, st in enumerate(states_list) if e_nfa in st}
    return _minimize_raw_dfa(raw_trans, raw_acc, q_max=q_max, digest=digest)


def _intersect_dfas(a: SchemaDFA, b: SchemaDFA, q_max: int, digest: str = "") -> SchemaDFA:
    """Exact product-automaton intersection `L(a) ∩ L(b)` with Hopcroft minimization."""
    pair_map: dict[tuple[int, int], int] = {(0, 0): 0}
    pairs: list[tuple[int, int]] = [(0, 0)]
    raw_trans: list[list[int]] = []
    dq = deque([0])
    cap = 16 * q_max + 1024
    while dq:
        idx = dq.popleft()
        qa, qb = pairs[idx]
        if len(pairs) > cap:
            raise ValueError("product DFA exceeded state cap")
        row = [-1] * 256
        for byte_v in range(256):
            na = int(a.trans[qa, byte_v])
            if na < 0:
                continue
            nb = int(b.trans[qb, byte_v])
            if nb < 0:
                continue
            pr = (na, nb)
            ti = pair_map.get(pr)
            if ti is None:
                ti = len(pairs)
                pair_map[pr] = ti
                pairs.append(pr)
                dq.append(ti)
            row[byte_v] = ti
        raw_trans.append(row)
    raw_acc = {i for i, (qa, qb) in enumerate(pairs) if qa in a.accept and qb in b.accept}
    return _minimize_raw_dfa(raw_trans, raw_acc, q_max=q_max, digest=digest)


def _json_str_char_nfa(nb: _NFA) -> tuple[int, int]:
    r"""Single Unicode scalar value unit (JSON Schema Draft 2020-12 §6.3.1):
      - Direct RFC-3629 UTF-8 scalar value (`1..4` bytes, excluding surrogates/overlongs);
      - Single-char JSON escape (`\"`, `\\`, `\/`, `\b`, `\f`, `\n`, `\r`, `\t`);
      - BMP `\uXXXX` excluding UTF-16 surrogates (`0000..D7FF`, `E000..FFFF`);
      - Valid UTF-16 surrogate pair `\uD[89abAB]XX\uD[c-fC-F]XX` counted as ONE character (`U+10000..U+10FFFF`)."""
    hex_non_d = b"0123456789abcefABCEF"
    u_bmp_nond = nb.seq([nb.lit(b"\\u"), nb.charset(hex_non_d)] + [nb.charset(_HEX_BYTES) for _ in range(3)])
    u_bmp_d = nb.seq([nb.lit(b"\\u"), nb.charset(b"dD"), nb.charset(b"01234567"), nb.charset(_HEX_BYTES), nb.charset(_HEX_BYTES)])
    u_surr_pair = nb.seq([
        nb.lit(b"\\u"), nb.charset(b"dD"), nb.charset(b"89abAB"), nb.charset(_HEX_BYTES), nb.charset(_HEX_BYTES),
        nb.lit(b"\\u"), nb.charset(b"dD"), nb.charset(b"cdefCDEF"), nb.charset(_HEX_BYTES), nb.charset(_HEX_BYTES),
    ])
    utf8_2 = nb.seq([nb.charset(bytes(range(0xC2, 0xE0))), nb.charset(bytes(range(0x80, 0xC0)))])
    utf8_3a = nb.seq([nb.lit(b"\xE0"), nb.charset(bytes(range(0xA0, 0xC0))), nb.charset(bytes(range(0x80, 0xC0)))])
    utf8_3b = nb.seq([nb.charset(bytes([*range(0xE1, 0xED), *range(0xEE, 0xF0)])), nb.charset(bytes(range(0x80, 0xC0))), nb.charset(bytes(range(0x80, 0xC0)))])
    utf8_3c = nb.seq([nb.lit(b"\xED"), nb.charset(bytes(range(0x80, 0xA0))), nb.charset(bytes(range(0x80, 0xC0)))])
    utf8_4a = nb.seq([nb.lit(b"\xF0"), nb.charset(bytes(range(0x90, 0xC0))), nb.charset(bytes(range(0x80, 0xC0))), nb.charset(bytes(range(0x80, 0xC0)))])
    utf8_4b = nb.seq([nb.charset(bytes(range(0xF1, 0xF4))), nb.charset(bytes(range(0x80, 0xC0))), nb.charset(bytes(range(0x80, 0xC0))), nb.charset(bytes(range(0x80, 0xC0)))])
    utf8_4c = nb.seq([nb.lit(b"\xF4"), nb.charset(bytes(range(0x80, 0x90))), nb.charset(bytes(range(0x80, 0xC0))), nb.charset(bytes(range(0x80, 0xC0)))])
    return nb.alt([
        nb.charset(_SAFE_STR_BYTES),
        nb.seq([nb.lit(b"\\"), nb.charset(_ESC_BYTES)]),
        u_bmp_nond, u_bmp_d, u_surr_pair,
        utf8_2, utf8_3a, utf8_3b, utf8_3c, utf8_4a, utf8_4b, utf8_4c,
    ])


_BALANCED_VAL_DFA_CACHE: dict[int, SchemaDFA] = {}


def _get_balanced_json_val_dfa(max_depth: int = 4) -> SchemaDFA:
    cached = _BALANCED_VAL_DFA_CACHE.get(max_depth)
    if cached is not None:
        return cached
    atom_ch = bytes(b for b in range(0x20, 0x7F) if b not in (ord(","), ord("["), ord("]"), ord("{"), ord("}"), ord('"')))

    def _str_lit(nb: _NFA) -> tuple[int, int]:
        return nb.seq([nb.lit(b'"'), nb.star(_json_str_char_nfa(nb)), nb.lit(b'"')])

    nb0 = _NFA()
    tok0 = nb0.alt([_str_lit(nb0), nb0.plus(nb0.charset(atom_ch))])
    s0, e0 = nb0.alt([tok0, nb0.lit(b"[]"), nb0.lit(b"{}")])
    cur_dfa = _nfa_to_dfa(nb0, s0, e0, q_max=512)
    for _ in range(max_depth):
        nb = _NFA()
        str_u = _str_lit(nb)
        tok_u = nb.alt([str_u, nb.plus(nb.charset(atom_ch))])
        sub_arr = nb.alt([
            nb.lit(b"[]"),
            nb.seq([nb.lit(b"["), nb.from_dfa(cur_dfa), nb.star(nb.seq([nb.lit(b","), nb.from_dfa(cur_dfa)])), nb.lit(b"]")]),
        ])
        pair_u = nb.seq([str_u, nb.lit(b":"), nb.from_dfa(cur_dfa)])
        sub_obj = nb.alt([
            nb.lit(b"{}"),
            nb.seq([nb.lit(b"{"), pair_u, nb.star(nb.seq([nb.lit(b","), pair_u])), nb.lit(b"}")]),
        ])
        su, eu = nb.alt([tok_u, sub_arr, sub_obj])
        cur_dfa = _nfa_to_dfa(nb, su, eu, q_max=1024)
    _BALANCED_VAL_DFA_CACHE[max_depth] = cur_dfa
    return cur_dfa


def _build_structural_nfa(nfa: _NFA, sch: dict, defs: dict, q_max: int, depth: int) -> tuple[int, int]:
    has_closed_peer = any(k in sch for k in ("$ref", "enum", "const", "anyOf"))

    def _balanced_json_val(_d_bal: int = 0) -> tuple[int, int]:
        return nfa.from_dfa(_get_balanced_json_val_dfa(4))

    typ = sch.get("type")
    if typ is None:
        # Per JSON Schema Draft 2020-12: when `type` is omitted alongside `enum`/`anyOf`/`const`,
        # type-specific keywords restrict values of that JSON type while passing values of other JSON types!
        if any(k in sch for k in ("items", "minItems", "maxItems")):
            arr_b = _build_structural_nfa(nfa, {**sch, "type": "array"}, defs, q_max, depth + 1)
            if has_closed_peer:
                non_arr_atom = bytes(b for b in range(0x20, 0x7F) if b not in (ord(","), ord("["), ord("]"), ord("{"), ord("}"), ord('"')))
                str_b = _build_structural_nfa(nfa, {"type": "string"}, defs, q_max, depth + 1)
                pair_b = nfa.seq([str_b, nfa.lit(b":"), _balanced_json_val(0)])
                obj_b = nfa.alt([nfa.lit(b"{}"), nfa.seq([nfa.lit(b"{"), pair_b, nfa.star(nfa.seq([nfa.lit(b","), pair_b])), nfa.lit(b"}")])])
                return nfa.alt([arr_b, str_b, nfa.plus(nfa.charset(non_arr_atom)), obj_b])
            return arr_b
        elif any(k in sch for k in ("properties", "required", "additionalProperties")):
            typ = "object"
        elif any(k in sch for k in ("minLength", "maxLength")):
            typ = "string"
        elif any(k in sch for k in ("minimum", "maximum")):
            raise ValueError("numeric bounds require explicit 'type': 'integer'")
        else:
            raise ValueError("schema node requires 'type', '$ref', 'const', 'enum', or 'anyOf'")

    if isinstance(typ, list):
        if not typ:
            raise ValueError("type list must be non-empty")
        _kw_for = {
            "array": {"items", "minItems", "maxItems"},
            "object": {"properties", "required", "additionalProperties"},
            "string": {"minLength", "maxLength"},
            "integer": {"minimum", "maximum"},
            "number": {"minimum", "maximum"},
        }
        all_type_kws = {"items", "minItems", "maxItems", "properties", "required", "additionalProperties", "minLength", "maxLength", "minimum", "maximum"}
        branches_t = []
        for t in typ:
            keep = _kw_for.get(t, set())
            sub_sch = {k: v for k, v in sch.items() if k not in (all_type_kws - keep)}
            sub_sch["type"] = t
            branches_t.append(_build_structural_nfa(nfa, sub_sch, defs, q_max, depth + 1))
        return nfa.alt(branches_t)

    # Reject mismatched type-specific keywords so sibling constraints are NEVER silently ignored!
    if typ != "array" and any(k in sch for k in ("items", "minItems", "maxItems")):
        raise ValueError(f"array keywords cannot be combined with type={typ!r}")
    if typ != "object" and any(k in sch for k in ("properties", "required", "additionalProperties")):
        raise ValueError(f"object keywords cannot be combined with type={typ!r}")
    if typ != "string" and any(k in sch for k in ("minLength", "maxLength")):
        raise ValueError(f"string keywords cannot be combined with type={typ!r}")
    if typ not in ("integer", "number") and any(k in sch for k in ("minimum", "maximum")):
        raise ValueError(f"numeric keywords cannot be combined with type={typ!r}")

    if typ == "null":
        return nfa.lit(b"null")
    if typ == "boolean":
        return nfa.alt([nfa.lit(b"true"), nfa.lit(b"false")])
    if typ in ("integer", "number"):
        if sch.get("minimum") is not None or sch.get("maximum") is not None:
            lo, hi = sch.get("minimum"), sch.get("maximum")
            if typ == "integer" and isinstance(lo, int) and isinstance(hi, int) and 0 <= hi - lo <= 64:
                return nfa.alt([nfa.lit(str(v).encode("ascii")) for v in range(lo, hi + 1)])
            raise ValueError("unbounded numeric range not in v3 DFA dialect")
        sign = nfa.opt(nfa.lit(b"-"))
        int_body = nfa.alt([nfa.lit(b"0"), nfa.seq([nfa.charset(_NONZERO), nfa.star(nfa.charset(_DIGITS))])])
        if typ == "integer":
            return nfa.seq([sign, int_body])
        frac = nfa.opt(nfa.seq([nfa.lit(b"."), nfa.plus(nfa.charset(_DIGITS))]))
        return nfa.seq([sign, int_body, frac])

    if typ == "string":
        def ch_unit():
            return _json_str_char_nfa(nfa)

        min_l = int(sch.get("minLength", 0))
        if min_l < 0 or min_l > 64:
            raise ValueError("string minLength must lie in [0, 64]")
        max_l = sch.get("maxLength")
        if max_l is not None:
            max_l = int(max_l)
            if max_l < min_l or max_l > 64:
                raise ValueError("string maxLength must lie in [minLength, 64]")
            parts = [nfa.lit(b'"')] + [ch_unit() for _ in range(min_l)] + [nfa.opt(ch_unit()) for _ in range(max_l - min_l)] + [nfa.lit(b'"')]
            return nfa.seq(parts)
        return nfa.seq([nfa.lit(b'"')] + [ch_unit() for _ in range(min_l)] + [nfa.star(ch_unit()), nfa.lit(b'"')])

    if typ == "array":
        item_sch = sch.get("items")
        if item_sch is None and has_closed_peer:
            make_item = lambda: _balanced_json_val(0)
        elif isinstance(item_sch, dict):
            make_item = lambda: _build_schema_nfa(nfa, item_sch, defs, q_max, depth + 1)
        else:
            raise ValueError("array schema requires dict 'items'")
        min_i = int(sch.get("minItems", 0))
        if min_i < 0 or min_i > 16:
            raise ValueError("array minItems must lie in [0, 16]")
        max_i = sch.get("maxItems")
        if max_i is not None:
            max_i = int(max_i)
            if max_i < min_i or max_i > 16:
                raise ValueError("array maxItems must lie in [minItems, 16]")
            if max_i == 0:
                return nfa.lit(b"[]")
            branches = []
            if min_i == 0:
                branches.append(nfa.lit(b"[]"))
            for cnt in range(max(1, min_i), max_i + 1):
                seq_p = [nfa.lit(b"[")]
                for idx in range(cnt):
                    if idx > 0:
                        seq_p.append(nfa.lit(b","))
                    seq_p.append(make_item())
                seq_p.append(nfa.lit(b"]"))
                branches.append(nfa.seq(seq_p))
            return nfa.alt(branches)
        if min_i == 0:
            elem0 = make_item()
            elem_more = nfa.star(nfa.seq([nfa.lit(b","), make_item()]))
            return nfa.alt([nfa.lit(b"[]"), nfa.seq([nfa.lit(b"["), elem0, elem_more, nfa.lit(b"]")])])
        seq_p = [nfa.lit(b"[")]
        for idx in range(min_i):
            if idx > 0:
                seq_p.append(nfa.lit(b","))
            seq_p.append(make_item())
        seq_p.append(nfa.star(nfa.seq([nfa.lit(b","), make_item()])))
        seq_p.append(nfa.lit(b"]"))
        return nfa.seq(seq_p)

    if typ == "object":
        if sch.get("additionalProperties") is not False:
            raise ValueError("strict object schema requires 'additionalProperties': false")
        props = sch.get("properties")
        if not isinstance(props, dict):
            raise ValueError("object schema requires 'properties' dict")
        req_set = set(sch.get("required") or [])
        if not req_set.issubset(props.keys()):
            raise ValueError("required keys must appear in properties")
        keys = sorted(props.keys())
        if not keys:
            return nfa.lit(b"{}")
        if len(keys) > 4:
            raise ValueError("strict object schema supports at most 4 properties")
        opt_keys = [k for k in keys if k not in req_set]
        branches = []
        for mask in range(1 << len(opt_keys)):
            chosen = {opt_keys[i] for i in range(len(opt_keys)) if (mask >> i) & 1}
            sub = [k for k in keys if k in req_set or k in chosen]
            if not sub:
                branches.append(nfa.lit(b"{}"))
                continue
            for perm in itertools.permutations(sub):
                parts = [nfa.lit(b"{")]
                for idx, k in enumerate(perm):
                    pfx = ("," if idx > 0 else "") + json.dumps(k, ensure_ascii=False) + ":"
                    parts.append(nfa.lit(pfx.encode("utf-8")))
                    parts.append(_build_schema_nfa(nfa, props[k], defs, q_max, depth + 1))
                parts.append(nfa.lit(b"}"))
                branches.append(nfa.seq(parts))
        return nfa.alt(branches)

    raise ValueError(f"unsupported schema type: {typ!r}")


def _value_literal_nfa(nfa: _NFA, val) -> tuple[int, int]:
    if isinstance(val, dict):
        keys = sorted(val.keys())
        if not keys:
            return nfa.lit(b"{}")
        if len(keys) > 4:
            return nfa.lit(json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))
        branches = []
        for perm in itertools.permutations(keys):
            parts = [nfa.lit(b"{")]
            for idx, k in enumerate(perm):
                pfx = ("," if idx > 0 else "") + json.dumps(k, ensure_ascii=False) + ":"
                parts.append(nfa.lit(pfx.encode("utf-8")))
                parts.append(_value_literal_nfa(nfa, val[k]))
            parts.append(nfa.lit(b"}"))
            branches.append(nfa.seq(parts))
        return nfa.alt(branches)
    if isinstance(val, list):
        if not val:
            return nfa.lit(b"[]")
        parts = [nfa.lit(b"[")]
        for idx, item in enumerate(val):
            if idx > 0:
                parts.append(nfa.lit(b","))
            parts.append(_value_literal_nfa(nfa, item))
        parts.append(nfa.lit(b"]"))
        return nfa.seq(parts)
    return nfa.lit(json.dumps(val, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode("utf-8"))


def _parse_local_def_ref(ref: str) -> tuple[str, str]:
    """Decode RFC-6901 §6 URI-fragment JSON Pointer `#/$defs/<tok>` or `#/definitions/<tok>` into `(ns_prefix, raw_key)`."""
    if not isinstance(ref, str) or not ref.startswith("#"):
        raise ValueError(f"unsupported $ref: {ref!r}")
    frag = ref[1:]
    if re.search(r"%(?![0-9A-Fa-f]{2})", frag):
        raise ValueError(f"invalid percent-encoding in $ref: {ref!r}")
    try:
        ptr = urllib.parse.unquote(frag, encoding="utf-8", errors="strict")
    except UnicodeDecodeError as exc:
        raise ValueError(f"invalid UTF-8 percent-encoding in $ref: {ref!r}") from exc
    if any(0xD800 <= ord(ch) <= 0xDFFF for ch in ptr):
        raise ValueError(f"lone surrogate in $ref: {ref!r}")
    if not ptr.startswith("/"):
        raise ValueError(f"unsupported $ref: {ref!r}")
    parts = ptr.split("/")
    if len(parts) != 3 or parts[0] != "" or parts[1] not in ("$defs", "definitions"):
        raise ValueError(f"unsupported $ref: {ref!r}")
    tok = parts[2]
    if re.search(r"~(?![01])", tok):
        raise ValueError(f"invalid JSON Pointer escape in $ref: {ref!r}")
    raw_key = tok.replace("~1", "/").replace("~0", "~")
    return f"#/{parts[1]}/", raw_key


def _format_local_def_ref(ns_prefix: str, raw_key: str) -> str:
    """Encode `(ns_prefix, raw_key)` as an RFC-6901 §6 URI-fragment JSON Pointer."""
    ptr_tok = raw_key.replace("~", "~0").replace("/", "~1")
    return f"{ns_prefix}{urllib.parse.quote(ptr_tok, safe='~')}"


def _compile_sub_dfa(sch: dict, defs: dict, q_max: int, depth: int) -> SchemaDFA:
    if not isinstance(sch, dict):
        raise ValueError("schema node must be a dict")
    if depth > 16:
        raise ValueError("schema nesting depth > 16")
    bad = set(sch.keys()) - SUPPORTED_SCHEMA_KEYS
    if bad:
        raise ValueError(f"unsupported schema keywords {sorted(bad)}")

    # Collect EVERY active constraint family on `sch` and intersect all of them (never drop siblings!)
    conjuncts: list[SchemaDFA] = []

    inter_cap = max(q_max, 4096)
    if "$ref" in sch:
        ref = sch["$ref"]
        pfx, key = _parse_local_def_ref(ref)
        ns_map = defs.get(pfx, {})
        if key not in ns_map:
            raise ValueError(f"missing $ref target: {ref!r}")
        conjuncts.append(_compile_sub_dfa(ns_map[key], defs, inter_cap, depth + 1))

    if "const" in sch:
        nfa_c = _NFA()
        s_c, e_c = _value_literal_nfa(nfa_c, sch["const"])
        conjuncts.append(_nfa_to_dfa(nfa_c, s_c, e_c, q_max=inter_cap))

    if "enum" in sch:
        vals = sch["enum"]
        if not isinstance(vals, list) or not vals:
            raise ValueError("enum must be a non-empty list")
        nfa_e = _NFA()
        s_e, e_e = nfa_e.alt([_value_literal_nfa(nfa_e, v) for v in vals])
        conjuncts.append(_nfa_to_dfa(nfa_e, s_e, e_e, q_max=inter_cap))

    if "anyOf" in sch:
        subs = sch["anyOf"]
        if not isinstance(subs, list) or not subs:
            raise ValueError("anyOf must be a non-empty list")
        nfa_a = _NFA()
        s_a, e_a = nfa_a.alt([nfa_a.from_dfa(_compile_sub_dfa(sub, defs, inter_cap, depth + 1)) for sub in subs])
        conjuncts.append(_nfa_to_dfa(nfa_a, s_a, e_a, q_max=inter_cap))

    has_structural = bool(set(sch.keys()) & STRUCTURAL_KEYS)
    if has_structural:
        nfa_s = _NFA()
        s_s, e_s = _build_structural_nfa(nfa_s, sch, defs, inter_cap, depth)
        conjuncts.append(_nfa_to_dfa(nfa_s, s_s, e_s, q_max=inter_cap))

    if not conjuncts:
        raise ValueError("empty/unconstrained schema object is not a strict JSON Schema")

    acc_dfa = conjuncts[0]
    for nxt_dfa in conjuncts[1:]:
        acc_dfa = _intersect_dfas(acc_dfa, nxt_dfa, q_max=inter_cap)
    if acc_dfa.n_states > q_max:
        raise ValueError(f"minimized schema DFA has {acc_dfa.n_states} states > q_max={q_max}")
    return acc_dfa


def _build_schema_nfa(nfa: _NFA, sch: dict, defs: dict, q_max: int, depth: int = 0) -> tuple[int, int]:
    sub_dfa = _compile_sub_dfa(sch, defs, q_max=q_max, depth=depth)
    return nfa.from_dfa(sub_dfa)


TOOL_CALL_PREFIX_BYTES = b"<tool_call>"


def canonical_schema_cache_key(schema) -> str:
    """Schema-context-sensitive canonical serialization: normalizes schema-level unordered sets
    (`required`, list-valued `type`) and recurses ONLY into actual subschema positions (`properties`
    values, `$defs`/`definitions` values, `items`, `anyOf`), while preserving literal JSON values
    inside `const`, `enum`, and `default` verbatim (never reordering literal arrays or treating
    literal object keys like `"required"` as schema keywords)."""
    def _norm_lit(val):
        if isinstance(val, dict):
            return {k: _norm_lit(val[k]) for k in sorted(val.keys())}
        if isinstance(val, list):
            return [_norm_lit(x) for x in val]
        if isinstance(val, bool):
            return {"__fpn_bool__": val}
        return val

    def _norm_sch(node):
        if not isinstance(node, dict):
            return _norm_lit(node)
        out = {}
        for k in sorted(node.keys()):
            v = node[k]
            if k in (
                "const", "default", "title", "description", "$schema", "$ref",
                "additionalProperties", "minItems", "maxItems", "minLength", "maxLength",
                "minimum", "maximum",
            ):
                out[k] = _norm_lit(v)
            elif k == "enum":
                out[k] = [_norm_lit(x) for x in v] if isinstance(v, list) else _norm_lit(v)
            elif k == "required" and isinstance(v, list) and all(isinstance(x, str) for x in v):
                out[k] = sorted(set(v))
            elif k == "type" and isinstance(v, list) and all(isinstance(x, str) for x in v):
                out[k] = sorted(set(v))
            elif k in ("properties", "$defs", "definitions") and isinstance(v, dict):
                out[k] = {pk: _norm_sch(v[pk]) for pk in sorted(v.keys())}
            elif k == "items" and isinstance(v, dict):
                out[k] = _norm_sch(v)
            elif k == "anyOf" and isinstance(v, list):
                out[k] = [_norm_sch(sub) for sub in v]
            else:
                out[k] = _norm_lit(v)
        return out

    return json.dumps(_norm_sch(schema), sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def build_strict_tools_schema(tools: list, tool_choice=None) -> dict | None:
    """Extract and validate OpenAI-style `tools` when `strict: true` is declared.
    Returns the canonical JSON Schema over `{"name": <const>, "arguments": <parameters>}`
    (wrapped with `prefix_bytes = TOOL_CALL_PREFIX_BYTES` when compiling `SchemaDFA`),
    or `None` if no strict tool is present."""
    if not isinstance(tools, list) or not tools:
        return None
    strict_flags: list[bool] = []
    parsed_fns: list[tuple[str, dict]] = []
    for item in tools:
        if not isinstance(item, dict) or item.get("type", "function") != "function":
            raise ValueError("unsupported_tool_type")
        fn = item.get("function") if isinstance(item.get("function"), dict) else item
        is_strict = bool(item.get("strict") is True or fn.get("strict") is True)
        strict_flags.append(is_strict)
        if is_strict:
            fn_name = fn.get("name")
            if not isinstance(fn_name, str) or not fn_name:
                raise ValueError("invalid_strict_tool_name")
            params = fn.get("parameters")
            if params is None:
                params = {"type": "object", "properties": {}, "additionalProperties": False}
            if not isinstance(params, dict):
                raise ValueError("invalid_strict_tool_parameters")
            parsed_fns.append((fn_name, params))
    if not any(strict_flags):
        return None
    if not all(strict_flags):
        raise ValueError("mixed_strict_and_nonstrict_tools_unsupported")
    if tool_choice == "none":
        raise ValueError("strict_tools_with_tool_choice_none_unsupported")
    if isinstance(tool_choice, dict):
        tc_fn = (
            (tool_choice.get("function") or {}).get("name")
            if isinstance(tool_choice.get("function"), dict)
            else tool_choice.get("name")
        )
        if not isinstance(tc_fn, str) or not tc_fn:
            raise ValueError("invalid_tool_choice")
        parsed_fns = [(nm, prm) for nm, prm in parsed_fns if nm == tc_fn]
        if not parsed_fns:
            raise ValueError("unknown_tool_choice_function")

    def _rewrite_subschema_refs(node, pfx_tag: str):
        if not isinstance(node, dict):
            return node
        out = {}
        for k, v in node.items():
            if k in ("const", "enum", "default", "title", "description", "$schema"):
                out[k] = v
            elif k == "$ref" and isinstance(v, str):
                ns_pfx, raw_dk = _parse_local_def_ref(v)
                out[k] = _format_local_def_ref(ns_pfx, f"{pfx_tag}{raw_dk}")
            elif k in ("properties", "$defs", "definitions") and isinstance(v, dict):
                out[k] = {pk: _rewrite_subschema_refs(pv, pfx_tag) for pk, pv in v.items()}
            elif k == "items" and isinstance(v, dict):
                out[k] = _rewrite_subschema_refs(v, pfx_tag)
            elif k == "anyOf" and isinstance(v, list):
                out[k] = [_rewrite_subschema_refs(sub, pfx_tag) for sub in v]
            else:
                out[k] = v
        return out

    hoisted_defs: dict[str, dict] = {}
    hoisted_definitions: dict[str, dict] = {}
    call_branches = []
    for t_idx, (nm, prm) in enumerate(parsed_fns):
        pfx_t = f"__fpn_tool{t_idx}__"
        prm_clean = dict(prm)
        raw_d = prm_clean.pop("$defs", None)
        raw_defs2 = prm_clean.pop("definitions", None)
        if isinstance(raw_d, dict):
            for dk, dv in raw_d.items():
                hoisted_defs[f"{pfx_t}{dk}"] = _rewrite_subschema_refs(dv, pfx_t)
        if isinstance(raw_defs2, dict):
            for dk, dv in raw_defs2.items():
                hoisted_definitions[f"{pfx_t}{dk}"] = _rewrite_subschema_refs(dv, pfx_t)
        prm_rewritten = _rewrite_subschema_refs(prm_clean, pfx_t) if (isinstance(raw_d, dict) or isinstance(raw_defs2, dict)) else prm_clean
        call_branches.append({
            "type": "object",
            "properties": {
                "name": {"const": nm},
                "arguments": prm_rewritten,
            },
            "required": ["name", "arguments"],
            "additionalProperties": False,
        })
    root_out: dict = dict(call_branches[0]) if len(call_branches) == 1 else {"anyOf": call_branches}
    if hoisted_defs:
        root_out["$defs"] = hoisted_defs
    if hoisted_definitions:
        root_out["definitions"] = hoisted_definitions
    return root_out


def extract_strict_policy_from_request(body: dict) -> tuple[dict, bytes, bytes, str] | None:
    """Return `(schema_dict, prefix_bytes, suffix_bytes, policy_kind)` for `response_format`,
    `text.format`, OR `tools` (`strict: true`), rejecting conflicting dual specifications."""
    json_sch = None
    rf = body.get("response_format")
    if isinstance(rf, dict) and rf.get("type") == "json_schema":
        js = rf.get("json_schema") or {}
        if js.get("strict", True):
            if not isinstance(js.get("schema"), dict):
                raise ValueError("invalid_schema")
            json_sch = js["schema"]
    tf = (body.get("text") or {}).get("format") if isinstance(body.get("text"), dict) else None
    if isinstance(tf, dict) and tf.get("type") == "json_schema":
        if tf.get("strict", True):
            if not isinstance(tf.get("schema"), dict):
                raise ValueError("invalid_schema")
            if json_sch is not None and canonical_schema_cache_key(json_sch) != canonical_schema_cache_key(tf["schema"]):
                raise ValueError("conflicting_structured_outputs")
            json_sch = tf["schema"]

    tools_sch = build_strict_tools_schema(body.get("tools"), body.get("tool_choice")) if body.get("tools") else None
    if json_sch is not None and tools_sch is not None:
        raise ValueError("conflicting_structured_outputs")
    if json_sch is not None:
        return json_sch, b"", b"", "json_schema"
    if tools_sch is not None:
        return tools_sch, TOOL_CALL_PREFIX_BYTES, b"", "strict_tools"
    return None


def compile_json_schema_dfa(
    schema: dict,
    *,
    prefix_bytes: bytes = b"",
    suffix_bytes: bytes = b"",
    q_max: int = Q_MAX_DEFAULT,
) -> SchemaDFA:
    canon = json.dumps({"schema": json.loads(canonical_schema_cache_key(schema)), "pre": prefix_bytes.hex(), "suf": suffix_bytes.hex()}, sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(canon.encode("utf-8")).hexdigest()
    if not isinstance(schema, dict):
        raise ValueError("schema must be a dict")
    defs = {
        "#/$defs/": dict(schema["$defs"]) if isinstance(schema.get("$defs"), dict) else {},
        "#/definitions/": dict(schema["definitions"]) if isinstance(schema.get("definitions"), dict) else {},
    }

    core_dfa = _compile_sub_dfa(schema, defs, q_max=q_max, depth=0)
    if not prefix_bytes and not suffix_bytes:
        return SchemaDFA(n_states=core_dfa.n_states, trans=core_dfa.trans, accept=core_dfa.accept, schema_sha256=digest)

    nfa = _NFA()
    parts = []
    if prefix_bytes:
        parts.append(nfa.lit(prefix_bytes))
    parts.append(nfa.from_dfa(core_dfa))
    if suffix_bytes:
        parts.append(nfa.lit(suffix_bytes))
    s_nfa, e_nfa = nfa.seq(parts)
    return _nfa_to_dfa(nfa, s_nfa, e_nfa, q_max=q_max, digest=digest)


def _gpt2_unicode_to_byte() -> dict[str, int]:
    bs = (
        list(range(ord("!"), ord("~") + 1))
        + list(range(ord("¡"), ord("¬") + 1))
        + list(range(ord("®"), ord("ÿ") + 1))
    )
    cs = bs[:]
    n = 0
    for b in range(256):
        if b not in bs:
            bs.append(b)
            cs.append(256 + n)
            n += 1
    return {chr(c): b for b, c in zip(bs, cs)}


_GPT2_BYTE_DEC = _gpt2_unicode_to_byte()


def token_bytes_from_hf_tokenizer(tok, V: int | None = None) -> list[bytes | None]:
    """Extract the exact lossless raw byte slice of every public tokenizer ID `0 .. len(tok) - 1`
    WITHOUT `U+FFFD` replacement corruption on multi-token UTF-8 sequences (e.g. `🦦` split across
    `b'\\xf0\\x9f\\xa6'` + `b'\\xa6'` in byte-level BPE), WITHOUT filtering `all_special_ids`, and
    WITHOUT reading private checkpoint `hf_cfg['vocab_size']` padding."""
    n_v = int(len(tok)) if V is None else int(V)
    out: list[bytes | None] = [None] * n_v

    bt = getattr(tok, "backend_tokenizer", None)
    if bt is not None and hasattr(bt, "to_str") and hasattr(tok, "convert_ids_to_tokens"):
        try:
            bt_cfg = json.loads(bt.to_str())
            added = {
                int(a["id"]): str(a["content"]).encode("utf-8")
                for a in bt_cfg.get("added_tokens", [])
                if isinstance(a, dict) and "id" in a and "content" in a
            }
            dec_str = json.dumps(bt_cfg.get("decoder") or {})
            is_byte_level = "ByteLevel" in dec_str
            is_spm_byte_fb = "ByteFallback" in dec_str or "Metaspace" in dec_str
            if is_byte_level:
                for i in range(n_v):
                    if i in added:
                        out[i] = added[i]
                    else:
                        ts = tok.convert_ids_to_tokens(i)
                        if isinstance(ts, str) and all(ch in _GPT2_BYTE_DEC for ch in ts):
                            out[i] = bytes(_GPT2_BYTE_DEC[ch] for ch in ts)
                        else:
                            out[i] = tok.decode([i], clean_up_tokenization_spaces=False, skip_special_tokens=False).encode("utf-8")
                return out
            if is_spm_byte_fb:
                for i in range(n_v):
                    if i in added:
                        out[i] = added[i]
                    else:
                        ts = tok.convert_ids_to_tokens(i)
                        if isinstance(ts, str) and len(ts) == 6 and ts.startswith("<0x") and ts.endswith(">"):
                            out[i] = bytes([int(ts[3:5], 16)])
                        elif isinstance(ts, str):
                            out[i] = ts.replace("▁", " ").encode("utf-8")
                        else:
                            out[i] = tok.decode([i], clean_up_tokenization_spaces=False, skip_special_tokens=False).encode("utf-8")
                return out
        except Exception:
            pass

    for i in range(n_v):
        try:
            s = tok.decode([i], clean_up_tokenization_spaces=False, skip_special_tokens=False)
            out[i] = s.encode("utf-8")
        except Exception:
            out[i] = None
    return out


def _prepare_schema_dfa_leaves(
    env: FTC.FullInferenceEnvelope,
    schema_dfa: SchemaDFA,
    token_bytes: list[bytes | None],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n_state_slots = 1 << env.dfa_state_bits
    dfa_tok_bits = env.dfa_tree_depth - env.dfa_state_bits
    n_tok_slots = 1 << dfa_tok_bits
    if schema_dfa.n_states > n_state_slots:
        raise ValueError(
            f"SchemaDFA needs {schema_dfa.n_states} states, exceeds 2^dfa_state_bits = {n_state_slots}"
        )
    next_q, allowed, accept_after = schema_dfa.compile_token_masks(token_bytes)
    V = next_q.shape[1]
    if V > n_tok_slots:
        raise ValueError(f"Vocabulary V={V} exceeds 2^dfa_tok_bits={n_tok_slots}")

    leaves = np.zeros((1 << env.dfa_tree_depth, 4), dtype=np.uint64)
    for st in range(schema_dfa.n_states):
        base = st * n_tok_slots
        nq_clamped = np.maximum(next_q[st], 0).astype(np.int64)
        acc_i = accept_after[st].astype(np.int64)
        alw_i = allowed[st].astype(np.int64)
        leaves[base:base + V, 0] = (4 * nq_clamped + 2 * acc_i + alw_i).astype(np.uint64)
    return leaves, next_q, allowed, accept_after


def build_schema_dfa_root_only(
    env: FTC.FullInferenceEnvelope,
    schema_dfa: SchemaDFA,
    token_bytes: list[bytes | None],
    *,
    B=None,
) -> tuple[int, int, int, int]:
    """Compute ONLY the 32B Poseidon2 `dfa_root` (retaining `0 B` of intermediate Merkle levels in RAM)."""
    from ..backend import poseidon2 as PS

    leaves, _, _, _ = _prepare_schema_dfa_leaves(env, schema_dfa, token_bytes)
    Bk = P2M._p2_backend(B)
    if getattr(Bk, "name", "") == "cupy" and hasattr(Bk, "p2_merkle_root_only"):
        return Bk.p2_merkle_root_only(leaves, env.dfa_tree_depth, PS._RC_FLAT, PS._DIAG, P2M.TAG_NODE)
    tree = P2M.Poseidon2Tree.build(leaves, depth=env.dfa_tree_depth, B=Bk)
    return tuple(int(x) for x in tree.root)


def build_schema_dfa_merkle_tree(
    env: FTC.FullInferenceEnvelope,
    schema_dfa: SchemaDFA,
    token_bytes: list[bytes | None],
    *,
    B=None,
) -> tuple[P2M.Poseidon2Tree, np.ndarray, np.ndarray, np.ndarray]:
    """Compile `schema_dfa` into `(dfa_tree, next_q, allowed, accept_after)` with ZERO private stop-token inputs!
    Each leaf `(st, tok)` stores `4 * next_q_clamped + 2 * accept_after + allowed`."""
    leaves, next_q, allowed, accept_after = _prepare_schema_dfa_leaves(env, schema_dfa, token_bytes)
    tree = P2M.Poseidon2Tree.build(leaves, depth=env.dfa_tree_depth, B=B)
    return tree, next_q, allowed, accept_after


def eval_schema_dfa_trajectory(
    vis_tokens: list[int],
    next_q: np.ndarray,
    accept_after: np.ndarray,
    *,
    dfa_init_state: int = 0,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Trace `(states[0..len(vis_tokens)], allowed_flags, accept_after_flags)` across `vis_tokens`."""
    states = [int(dfa_init_state)]
    alw = np.zeros(len(vis_tokens), dtype=np.uint8)
    acc = np.zeros(len(vis_tokens), dtype=np.uint8)
    Q_cap, V = next_q.shape
    for idx, tk in enumerate(vis_tokens):
        cur = states[-1]
        t = int(tk)
        if 0 <= cur < Q_cap and 0 <= t < V and int(next_q[cur, t]) >= 0:
            alw[idx] = 1
            acc[idx] = 1 if bool(accept_after[cur, t]) else 0
            states.append(int(next_q[cur, t]))
        else:
            alw[idx] = 0
            acc[idx] = 0
            states.append(0)
    return states, alw, acc
