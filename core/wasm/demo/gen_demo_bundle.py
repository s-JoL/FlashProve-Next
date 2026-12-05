#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Generate the browser demo bundle in `docs/wasm/demo/` (CPU only, no GPU, no model weights).

The bundle is one real `FPN2` Relation 2 v2 proof (`fpn2-llm-std-v1`, `Q = 128`, fixed 8 MiB container) of a small
demonstration circuit. It is NOT an LLM forward pass; it exercises the same container format, the same
`CircuitDesc` v2 decoder and the same verifier code path:

  * public inputs (`FPN2PUB\\0`): a 12-token sequence and its length, bound in-circuit by a Horner accumulator over
    a Fiat-Shamir challenge (`AstNode::PublicHorner`) and a running counter (`AstNode::Public`);
  * a product gate `c = a * b` over every row (zerocheck / sumcheck);
  * a 6-bit range table `[0, 64)` that every token and every `a`, `b` must hit (LogUp lookup, GKR).

Outputs (`docs/wasm/demo/`):
  proof.fpn2.gz   the exact 8,388,608-byte container, gzip-compressed for transport (the page inflates it with the
                  browser's built-in DecompressionStream; the verifier always sees the raw 8 MiB bytes)
  desc.bin        canonical CircuitDesc v2; circuit_root = BLAKE2b-256("FPN2-CDESC-v2", desc.bin)
  pub.bin         canonical FPN2PUB\\0 public inputs
  manifest.json   pins (circuit_root, stmt_digest), sizes, SHA-256 of every file, and the three 1-byte tamper
                  offsets with the reject code each one must produce

Run from the repository root with a Python that has NumPy:
  python3 core/wasm/demo/gen_demo_bundle.py
then cross-check with all three verifiers:
  python3 core/wasm/demo/check_demo_bundle.py
"""
from __future__ import annotations

import gzip
import hashlib
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np  # noqa: E402

from prover.fpn_prover.backend import relation2 as R2  # noqa: E402
from prover.fpn_prover.backend.field import P, ZERO, hadd, hf, hmul  # noqa: E402
from prover.fpn_prover.circuit import dsl as G  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402

OUT = ROOT / "docs" / "wasm" / "demo"
STMT_DOMAIN = b"FPN2-WEB-DEMO-v1\x00"
# A short public token sequence (values < 64 so they fall inside the range table).
TOKENS = [17, 42, 5, 63, 8, 31, 0, 26, 50, 12, 39, 7]
C_P = 8 * 1024 * 1024
# One-byte tampers (XOR 0x01) shown on the page. Offsets are container byte offsets; the body layout is fixed by
# `desc.bin`, so they hold for every proof of this circuit. Regions follow the verifier's parse order
# (`core/src/relation2.rs`): 128-byte header; body copies of circuit_root and stmt_digest (bytes 128..191); one
# 32-byte Merkle root per commitment group (3 groups here, bytes 192..287; group 0 is the first phase-1 group), all
# absorbed into Fiat-Shamir before any challenge; the GKR batch for the LogUp lookup; the constraint sumcheck; the
# PCS openings; then zero padding up to C_P. check_demo_bundle.py asserts all three verifiers agree on each code.
TAMPERS = [
    {"id": "root", "label": "phase-1 commitment root (group 0)", "offset": 192 + 7, "xor": 1, "expect": "E_GKR"},
    {"id": "sumcheck", "label": "constraint sumcheck message", "offset": 6000, "xor": 1, "expect": "E_SUMCHECK"},
    {"id": "padding", "label": "zero padding (last byte)", "offset": C_P - 1, "xor": 1, "expect": "E_PADDING"},
]


def build_and_prove() -> R2.Relation2Artifacts:
    ctx = G.Ctx(True)
    cir = ctx.cir
    pub_vals = [len(TOKENS)]
    pub_n = R2.PublicAtom(0, pub_vals[0])
    ch0 = R2.ChallengeAtom(phase=0, idx=0)
    ph0 = R2.PublicHornerAtom(seq_idx=0, phase=0, ch_idx=0)

    sp = ctx.space("demo", [("t", 6)], padded=False)
    n = sp.content

    # Public token sequence, bound by a counter (Public) and a Horner accumulator (PublicHorner).
    tok = np.zeros(n, dtype=np.int64)
    act = np.zeros(n, dtype=np.uint8)
    tok[:len(TOKENS)] = TOKENS
    act[:len(TOKENS)] = 1
    cnt = np.zeros(n, dtype=np.int64)
    for i in range(n - 1):
        cnt[i + 1] = cnt[i] + int(act[i])
    c_tok = sp.col("tok", tok, phase=1)
    c_act = sp.col("act", act, phase=1)
    c_cnt = sp.col("cnt", cnt, phase=1)
    sp.zero(c_act.ex * (c_act.ex - Z.Ex.const(1)), tag="act_bool")
    sp.zero(sp.ind(t=0) * c_cnt.ex, tag="cnt_init")
    sp.zero(sp.lt("t", n - 1) * (c_cnt.on(sp, shift=1) - c_cnt.ex - c_act.ex), tag="cnt_step")
    sp.zero(sp.ind(t=n - 1) * (c_cnt.ex - Z.Ex.atom(pub_n)), tag="cnt_pub")

    # Product gate c = a * b.
    a_v = (np.arange(n, dtype=np.int64) * 2 + 1) % 64
    b_v = (np.arange(n, dtype=np.int64) * 3 + 2) % 64
    c_a, c_b = sp.col("a", a_v, phase=1), sp.col("b", b_v, phase=1)
    c_c = sp.col("c", a_v * b_v, phase=1)
    sp.zero(c_a.ex * c_b.ex - c_c.ex, tag="mul")

    # 6-bit range table [0, 64): tok, a and b must all be table members.
    idx_ex = Z.Ex.atom(Z.IndexP(list(range(6)), 1))
    lk = cir.lookups["rng64"] = Z.Lookup("rng64")
    lk.table = (6, [idx_ex])
    lk.table_vals = [np.arange(64, dtype=np.int64)]
    lk.mult = cir.vec("mult:rng64", 6, 64, phase=1, tail=0)
    ones = np.ones(n, dtype=np.int64)
    for col, vals in ((c_tok, tok), (c_a, a_v), (c_b, b_v)):
        cir.lookup("rng64", sp.nv, [col.ex], sel=sp.sel(), vals=[vals], sel_vals=ones)

    # Phase 10: Horner accumulator over the challenge squeezed after phase 1.
    v_acc = cir.vec("acc", sp.nv, sp.content, phase=10, tail=0)
    v_acc.is_ext = True
    ex_acc = Z.Ex.atom(Z.View(v_acc))
    ex_nxt = Z.Ex.atom(Z.View(v_acc, shift=1))
    ex_r = Z.Ex.atom(ch0)
    sp.zero(sp.ind(t=0) * ex_acc, tag="acc_init")
    sp.zero(sp.lt("t", n - 1) * (ex_nxt - ex_acc - c_act.ex * (ex_acc * (ex_r - Z.Ex.const(1)) + c_tok.ex)),
            tag="acc_step")
    sp.zero(sp.ind(t=n - 1) * (ex_acc - Z.Ex.atom(ph0)), tag="acc_pub_horner")

    def fill_acc(_cir, phase_chs):
        r0 = phase_chs[0][0]
        acc = np.zeros((3, n), dtype=np.uint64)
        cur = ZERO
        for t in range(n - 1):
            if act[t]:
                cur = hadd(hmul(cur, r0), hf(int(tok[t]) % P))
            acc[:, t + 1] = cur
        v_acc.vals = acc

    raw_pub = R2.encode_public_inputs(pub_vals, [TOKENS])
    return R2.prove_relation2_multiphase(
        cir,
        [(1, 1, None), (10, 0, fill_acc)],
        {(0, 0): ch0},
        STMT_DOMAIN + raw_pub,
        public_vals=pub_vals,
        public_seqs=[TOKENS],
        public_horner_atoms=[ph0],
        profile=R2.LLM_STD_V1,
        queries=128,
        gkr_masks=8,
        use_k1=False,
    )


def main() -> int:
    art = build_and_prove()
    assert len(art.container) == R2.LLM_STD_V1["c_p"] == C_P
    OUT.mkdir(parents=True, exist_ok=True)
    gz = gzip.compress(art.container, compresslevel=9, mtime=0)
    files = {"proof.fpn2.gz": gz, "desc.bin": art.desc, "pub.bin": art.public_inputs}
    for name, blob in files.items():
        (OUT / name).write_bytes(blob)
    manifest = {
        "format": "FPN2 Relation 2 v2 (CircuitDesc v2, FPN2PUB public inputs)",
        "profile": art.profile_name,
        "queries": 128,
        "circuit": "demonstration circuit: 12 public tokens bound by Horner + counter, product gate, "
                   "6-bit range lookup (not an LLM forward pass)",
        "circuit_root": art.circuit_root.hex(),
        "stmt_digest": art.stmt_digest.hex(),
        "stmt_domain": STMT_DOMAIN.decode("ascii").rstrip("\x00"),
        "public_tokens": TOKENS,
        "container_bytes": len(art.container),
        "body_used_bytes": art.body_used,
        "sha256": {
            "proof.fpn2": hashlib.sha256(art.container).hexdigest(),
            **{k: hashlib.sha256(v).hexdigest() for k, v in files.items()},
        },
        "sizes": {k: len(v) for k, v in files.items()},
        "tamper": TAMPERS,
    }
    (OUT / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(f"container {len(art.container):,} B (body {art.body_used:,} B) -> proof.fpn2.gz {len(gz):,} B; "
          f"desc {len(art.desc):,} B; pub {len(art.public_inputs):,} B")
    print(f"circuit_root {art.circuit_root.hex()}\nstmt_digest  {art.stmt_digest.hex()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
