#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""End-to-end WASM32 Browser/Node.js Verifier test on a real `8 MiB FPN2` Relation 2 v2 (`Q = 128`) proof.

Confirms the standalone zero-dependency `fpn_wasm.wasm` (built from `core/wasm` with
`#![forbid(unsafe_code)]` `fpn-core`) accepts an honest multi-phase `Relation 2 v2` proof
(`FPN2PUB\\0`, `AstNode::Public`, `AstNode::PublicHorner`, `Q = 128`) and rejects tampered
inputs (`E_STMT_PINNED`, `E_PADDING`, `E_REDUCED_SECURITY`) via `core/wasm/fpn_verify.mjs`.
"""
from __future__ import annotations

import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
WASM_BIN = ROOT / "core" / "wasm" / "target" / "wasm32-unknown-unknown" / "release" / "fpn_wasm.wasm"
WASM_MJS = ROOT / "core" / "wasm" / "fpn_verify.mjs"

for p in (ROOT, ROOT / "prover", ROOT / "serve"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prover.fpn_prover.backend import relation2 as R2  # noqa: E402
from prover.fpn_prover.backend.field import ONE, P, ZERO, hadd, hf, hmul  # noqa: E402
from prover.fpn_prover.circuit import dsl as G  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402


def _build_multiphase_rel2_v2(*, queries: int = 128, _allow_weak: bool = False) -> R2.Relation2Artifacts:
    ctx = G.Ctx(True)
    cir = ctx.cir
    seq0 = [11, 22, 33, 44]
    pub_vals = [len(seq0)]
    pub_n = R2.PublicAtom(0, pub_vals[0])
    ch0 = R2.ChallengeAtom(phase=0, idx=0)
    ph0 = R2.PublicHornerAtom(seq_idx=0, phase=0, ch_idx=0)

    n_cap = 8
    sp = ctx.space("tok", [("t", 6)], padded=False, content=n_cap)
    tok_arr = np.zeros(n_cap, dtype=np.int64)
    is_act = np.zeros(n_cap, dtype=np.uint8)
    tok_arr[:len(seq0)] = seq0
    is_act[:len(seq0)] = 1
    cnt = np.zeros(n_cap, dtype=np.int64)
    for i in range(n_cap - 1):
        cnt[i + 1] = cnt[i] + int(is_act[i])

    c_tok = sp.col("tok", tok_arr, phase=1)
    c_act = sp.col("act", is_act, phase=1)
    c_cnt = sp.col("cnt", cnt, phase=1)
    sp.zero(c_act.ex * (c_act.ex - Z.Ex.const(1)), tag="act_bool")
    sp.zero(sp.ind(t=0) * c_cnt.ex, tag="cnt_init")
    sp.zero(sp.lt("t", n_cap - 1) * (c_cnt.on(sp, shift=1) - c_cnt.ex - c_act.ex), tag="cnt_step")
    sp.zero(sp.ind(t=n_cap - 1) * (c_cnt.ex - Z.Ex.atom(pub_n)), tag="cnt_pub")

    v_acc = cir.vec("acc", sp.nv, sp.content, phase=10, tail=0)
    v_acc.is_ext = True
    ex_acc = Z.Ex.atom(Z.View(v_acc))
    ex_nxt = Z.Ex.atom(Z.View(v_acc, shift=1))
    ex_r = Z.Ex.atom(ch0)
    sp.zero(sp.ind(t=0) * ex_acc, tag="acc_init")
    sp.zero(
        sp.lt("t", n_cap - 1) * (ex_nxt - ex_acc - c_act.ex * (ex_acc * (ex_r - Z.Ex.const(1)) + c_tok.ex)),
        tag="acc_step",
    )
    sp.zero(sp.ind(t=n_cap - 1) * (ex_acc - Z.Ex.atom(ph0)), tag="acc_pub_horner")

    def _fill_p10(_cir, phase_chs):
        r0 = phase_chs[0][0]
        acc = np.zeros((3, n_cap), dtype=np.uint64)
        cur = ZERO
        for t in range(n_cap - 1):
            if is_act[t]:
                cur = hadd(hmul(cur, r0), hf(int(tok_arr[t]) % P))
            acc[:, t + 1] = cur
        v_acc.vals = acc

    raw_pub = R2.encode_public_inputs(pub_vals, [seq0])
    stmt_bytes = b"FPN2-WASM-E2E-v2\x00" + raw_pub
    return R2.prove_relation2_multiphase(
        cir,
        [(1, 1, None), (10, 0, _fill_p10)],
        {(0, 0): ch0},
        stmt_bytes,
        public_vals=pub_vals,
        public_seqs=[seq0],
        public_horner_atoms=[ph0],
        profile=R2.LLM_STD_V1,
        queries=queries,
        gkr_masks=8,
        _allow_weak_queries_for_test=_allow_weak,
    )


@pytest.mark.skipif(
    not WASM_BIN.exists() or shutil.which("node") is None,
    reason="requires built core/wasm fpn_wasm.wasm and node",
)
def test_wasm32_verify_real_8mib_fpn2_rel2_v2_proof():
    art = _build_multiphase_rel2_v2(queries=128)
    art_weak = _build_multiphase_rel2_v2(queries=72, _allow_weak=True)
    assert len(art.container) == 8 * 1024 * 1024

    with tempfile.TemporaryDirectory() as td:
        p_proof = Path(td) / "proof.fpn2"
        p_desc = Path(td) / "desc.bin"
        p_pub = Path(td) / "pub.bin"
        p_badpad = Path(td) / "badpad.fpn2"
        p_weak = Path(td) / "weak.fpn2"
        p_weak_desc = Path(td) / "weak_desc.bin"
        p_proof.write_bytes(art.container)
        p_desc.write_bytes(art.desc)
        p_pub.write_bytes(art.public_inputs)
        p_badpad.write_bytes(art.container[:-1] + b"\x01")
        p_weak.write_bytes(art_weak.container)
        p_weak_desc.write_bytes(art_weak.desc)

        script = f"""
import assert from "node:assert/strict";
import fs from "node:fs";
import {{ loadVerifier }} from {json.dumps(str(WASM_MJS))};

const v = await loadVerifier({json.dumps(str(WASM_BIN))});
const proof = fs.readFileSync({json.dumps(str(p_proof))});
const circuitDesc = fs.readFileSync({json.dumps(str(p_desc))});
const publicInputs = fs.readFileSync({json.dumps(str(p_pub))});
const circuitRoot = {json.dumps(art.circuit_root.hex())};
const stmtDigest = {json.dumps(art.stmt_digest.hex())};

const ok = v.verifyRelation2({{ proof, circuitDesc, publicInputs, circuitRoot, stmtDigest }});
assert.deepEqual(ok, {{ ok: true, code: 0, error: "VERIFIED" }});

const badStmt = v.verifyRelation2({{ proof, circuitDesc, publicInputs, circuitRoot, stmtDigest: "00".repeat(32) }});
assert.equal(badStmt.ok, false);
assert.equal(badStmt.error, "E_STMT_PINNED");

const badPad = v.verifyRelation2({{
  proof: fs.readFileSync({json.dumps(str(p_badpad))}),
  circuitDesc, publicInputs, circuitRoot, stmtDigest
}});
assert.equal(badPad.ok, false);
assert.equal(badPad.error, "E_PADDING");

const weak = v.verifyRelation2({{
  proof: fs.readFileSync({json.dumps(str(p_weak))}),
  circuitDesc: fs.readFileSync({json.dumps(str(p_weak_desc))}),
  publicInputs,
  circuitRoot: {json.dumps(art_weak.circuit_root.hex())},
  stmtDigest: {json.dumps(art_weak.stmt_digest.hex())}
}});
assert.equal(weak.ok, false);
assert.equal(weak.error, "E_REDUCED_SECURITY");
"""
        proc = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True, timeout=60)
        assert proc.returncode == 0, f"node WASM verify failed:\nstdout={proc.stdout}\nstderr={proc.stderr}"
