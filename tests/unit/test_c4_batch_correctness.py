# SPDX-License-Identifier: Apache-2.0
"""C4 batched-prover correctness regressions (GPU when `FPN_GPU=1`).

1. Default envelope: a lock-step batch with parallel (forked) circuit compilation, batched host operators and
   device-resident groups emits standard containers that verify (Rust + detached Python) against an
   independently compiled `circuit_root`; containers share 0 non-zero 64 B blocks; a container replayed under
   another request's statement is rejected; and ONE witness-tampered request proven inside the batch
   (prover checks forced off) is rejected while its batch neighbours still verify.
2. Mixed families on the ONE unified circuit (Dense + Qwen3-MoE-FP8 + gpt-oss-MXFP4 synthetic checkpoints sharing
   one `circuit_root`): mixed-family batch verifies; a tampered request inside it is rejected.
"""
from __future__ import annotations

import copy
import os
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "verifier" / "python", ROOT / "tests" / "unit"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from prover.fpn_prover.backend import batch_prover as BP  # noqa: E402
from prover.fpn_prover.backend import cuda_engine as CE  # noqa: E402
from prover.fpn_prover.circuit import dsl as Z  # noqa: E402
from prover.fpn_prover.circuit import llm_v3 as LV3  # noqa: E402
from prover.fpn_prover.runtime import full_witness as FW  # noqa: E402
from prover.fpn_prover.backend.field import P  # noqa: E402

RUST = ROOT / "core" / "target" / "release" / "fpn-verify"


def _engine():
    if os.environ.get("FPN_GPU") == "1":
        return CE.CudaEngine()
    return CE.HostEngine()


def _blocks(art):
    mv = art.container
    return {mv[o:o + 64] for o in range(64, len(mv), 64)} - {bytes(64)}


def _verify(art, stmt, desc, root):
    if not RUST.exists():
        pytest.skip("Rust fpn-verify unavailable")
    ok, msg, _, _ = LV3.verify_llm_v3_dual(art, stmt, expected_desc=desc, expected_circuit_root=root, rust_bin=RUST)
    return ok, msg


def _tamper_attn(wit):
    w = copy.copy(wit)
    w.attn_yo_obs = np.array(wit.attn_yo_obs, copy=True)
    w.attn_yo_obs[0, 0] += 1 << 20     # one residual-weld observation far outside the certified error box
    return w


def _prove_forced(bp, reqs):
    old = Z.FORCE
    Z.FORCE = True                     # prover-side checks off: the verifier alone must catch the tamper
    try:
        return bp.prove_batch(reqs)
    finally:
        Z.FORCE = old


def test_default_env_batch_parallel_compile_isolation_and_tamper():
    pytest.importorskip("torch")
    from test_llm_v3_welded_e2e import SMALL_ENV
    cases = [FW.build_synthetic_full_case(SMALL_ENV, seed=s) for s in range(3)]
    reqs = [(c[3], c[4]) for c in cases]
    eng = _engine()
    bp = BP.BatchProver(SMALL_ENV, engine=eng, compile_workers=3)
    desc, root = LV3.compile_llm_v3_descriptor_and_root(SMALL_ENV)        # independent compile
    assert (desc, root) == (bp.expected_desc, bp.expected_circuit_root)
    arts = bp.prove_batch(reqs)
    if hasattr(eng, "cp"):
        assert bp.last_compile_stats["parallel_compiled"] == 3, bp.last_compile_stats
    for (stmt, _), art in zip(reqs, arts):
        assert _verify(art, stmt, desc, root) == (True, "VERIFIED")
    assert all(not (a & b) for a, b in combinations([_blocks(a) for a in arts], 2))
    ok, msg = _verify(arts[0], reqs[1][0], desc, root)                    # replay under another statement
    assert not ok and msg.startswith("REJECTED"), msg
    # one tampered request inside an otherwise honest batch
    forged = [reqs[0], (reqs[1][0], _tamper_attn(reqs[1][1])), reqs[2]]
    arts_f = _prove_forced(bp, forged)
    res = [_verify(a, s, desc, root) for (s, _), a in zip(forged, arts_f)]
    assert res[0] == (True, "VERIFIED") and res[2] == (True, "VERIFIED"), res
    assert not res[1][0] and res[1][1].startswith("REJECTED"), res


def test_unified_env_mixed_family_batch_and_tamper(tmp_path_factory):
    pytest.importorskip("torch")
    import test_c3_moe_all_experts_and_deadcode as C3
    base = tmp_path_factory.mktemp("c4uni")
    fams = ("dense", "qwen3moe_fp8", "gptoss_mxfp4")
    mcs = {}
    for i, f in enumerate(fams):
        ck = C3.write_ckpt(f, base / f, seed=C3.FAMILIES.index(f))
        mcs[f] = C3.FMC.MoEModelCommitment.build_from_safetensors(ck, C3.MENV, max_layers=C3.ENV.max_layers,
                                                                  max_rope_pos=C3.ENV.t_pad, sys_tokens=C3.SYS)
    reqs = []
    for f in fams:
        _trace, _dfa, stmt, wit, _fwd = C3._case(mcs[f])
        reqs.append((stmt, wit))
    eng = _engine()
    bp = BP.BatchProver(C3.ENV, engine=eng, compile_workers=3)
    arts = bp.prove_batch(reqs)
    ind = C3._desc(*reqs[2])                       # independent desc-only compile from ANOTHER family's request
    desc, root = ind.desc, ind.circuit_root
    assert (desc, root) == (bp.expected_desc, bp.expected_circuit_root)
    for (stmt, _), art in zip(reqs, arts):
        assert _verify(art, stmt, desc, root) == (True, "VERIFIED")
    assert all(not (a & b) for a, b in combinations([_blocks(a) for a in arts], 2))
    stmt1, wit1 = reqs[1]
    w = copy.copy(wit1)
    w.next_st_words = np.array(wit1.next_st_words, copy=True)
    w.next_st_words[0] = (int(w.next_st_words[0]) + 1) % P     # St_new preimage off by one
    arts_f = _prove_forced(bp, [reqs[0], (stmt1, w), reqs[2]])
    res = [_verify(a, s, desc, root) for (s, _), a in zip([reqs[0], (stmt1, w), reqs[2]], arts_f)]
    assert res[0] == (True, "VERIFIED") and res[2] == (True, "VERIFIED"), res
    assert not res[1][0] and res[1][1].startswith("REJECTED"), res


def test_width_one_batch_is_the_solo_prover():
    """A width-1 chunk runs through the solo prover (no lock-step rendezvous, so the solo VRAM reclaim policy applies):
    it emits a standard container that verifies against the independent root, and a forced witness tamper is still
    rejected."""
    pytest.importorskip("torch")
    from test_llm_v3_welded_e2e import SMALL_ENV
    c = FW.build_synthetic_full_case(SMALL_ENV, seed=7)
    stmt, wit = c[3], c[4]
    eng = _engine()
    bp = BP.BatchProver(SMALL_ENV, engine=eng, max_batch=1)
    seen = []
    orig = CE.run_lockstep_batch
    CE.run_lockstep_batch = lambda *a, **k: seen.append(1) or orig(*a, **k)
    try:
        arts = bp.prove_batch([(stmt, wit)])
        arts_f = _prove_forced(bp, [(stmt, _tamper_attn(wit))])
    finally:
        CE.run_lockstep_batch = orig
    assert not seen, "width-1 batch went through the lock-step rendezvous"
    desc, root = LV3.compile_llm_v3_descriptor_and_root(SMALL_ENV)
    assert _verify(arts[0], stmt, desc, root) == (True, "VERIFIED")
    ok, msg = _verify(arts_f[0], stmt, desc, root)
    assert not ok and msg.startswith("REJECTED"), msg
