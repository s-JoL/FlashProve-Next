# SPDX-License-Identifier: Apache-2.0
from dataclasses import fields
from fractions import Fraction
from itertools import combinations
from pathlib import Path
from time import perf_counter
import tracemalloc

import numpy as np
import pytest

from collections import Counter
import pickle
import subprocess
import sys
import tempfile

from prover.fpn_prover.backend import cuda_engine as CE
from prover.fpn_prover.backend import multi_gkr as MG
from prover.fpn_prover.backend import multi_pcs as MP
from prover.fpn_prover.backend import relation2
from prover.fpn_prover.backend.batch_prover import BatchProver
from prover.fpn_prover.backend.cuda_engine import HostEngine
from prover.fpn_prover.backend.field import P, hadd, hf, hmul
from prover.fpn_prover.circuit import dsl as G
from prover.fpn_prover.circuit import dsl as Z
from prover.fpn_prover.circuit import llm_v3
from prover.fpn_prover.runtime import full_witness
from prover.fpn_prover.runtime import ni_compact_slice as NI
from prover.fpn_prover.runtime.streaming_witness import (
    HASH_GRADE_40, HASH_GRADE_80, LongContextProfileRegistry,
    MmapModelCommitmentStore, StreamingTraceArchive,
)
from test_llm_v3_welded_e2e import SMALL_ENV


def assert_equal(left, right):
    if isinstance(left, np.ndarray):
        np.testing.assert_array_equal(left, right)
    elif isinstance(left, dict):
        assert left.keys() == right.keys()
        for key in left:
            assert_equal(left[key], right[key])
    elif isinstance(left, (list, tuple)):
        for x, y in zip(left, right, strict=True):
            assert_equal(x, y)
    else:
        assert left == right


def test_mapped_openings_and_witness(tmp_path):
    pytest.importorskip("torch")
    mc, trace, dfa, stmt, witness = full_witness.build_synthetic_full_case(SMALL_ENV, dfa_active=0)
    model_path, trace_path = tmp_path / "model", tmp_path / "trace"
    MmapModelCommitmentStore.save_from_commitment(mc, model_path)
    StreamingTraceArchive.save_from_commitment(trace, trace_path)
    tracemalloc.start()
    try:
        mapped = MmapModelCommitmentStore.open_readonly(model_path)
        pages = StreamingTraceArchive.open_readonly(trace_path, mc=mc)
        _, heap_peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    print(f"Mapped archive open peak allocations {heap_peak:,} B")
    assert heap_peak < 64 << 20
    assert mapped.model_id_bytes == mc.model_id_bytes
    assert pages.trace_root == trace.trace_root
    for original, archived in ((mc, mapped), (trace, pages)):
        for field in fields(original):
            arr = getattr(original, field.name)
            if isinstance(arr, np.ndarray) and arr.size:
                result = getattr(archived, field.name)
                assert isinstance(result, np.memmap)
                assert not result.flags.writeable
                assert_equal(arr, result)
        for level in archived.tree.levels:
            assert isinstance(level, np.memmap)
            assert not level.flags.writeable
    for path in (*model_path.iterdir(), *trace_path.iterdir()):
        assert path.stat().st_mode & 0o777 == 0o600
    actual = full_witness.extract_welded_witness(
        SMALL_ENV, stmt, mapped, pages, dfa, cot_tokens=witness.cot_tokens,
        stop_tokens=witness.stop_tokens, next_st_words=witness.next_st_words,
    )
    for field in fields(witness):
        if field.name != "unified":
            assert_equal(getattr(witness, field.name), getattr(actual, field.name))
    assert_equal(witness.unified["attn"], actual.unified["attn"])


@pytest.mark.parametrize("name,t_pad", [("4k", 4096), ("16k", 16384), ("32k", 32768)])
def test_context_capacity(name, t_pad):
    env = LongContextProfileRegistry.envelope(name)
    assert env.t_pad == env.m_emb == t_pad
    assert t_pad + 1 <= env.hist_blocks * 8 < t_pad + 9
    assert (1 << env.tok_bits) - 64 >= t_pad
    assert env.n_kv_pages_max * 16 == t_pad
    quarter = 1 << (env.trace_tree_depth - 2)
    assert t_pad * 65 <= quarter
    assert t_pad * 64 * 9 * env.menv.s_k_max <= quarter
    assert t_pad * 64 * env.max_q_heads == quarter // 2


@pytest.mark.parametrize("bits,budget", [(40, HASH_GRADE_40), (80, HASH_GRADE_80)])
def test_conditional_soundness(bits, budget):
    options = dict(seed_bias_bits=100, algebraic_degree_sum=1 << 40)
    half = Fraction(1, 2)
    assert budget.escape_bound(half, half, half, **options) <= Fraction(1, 1 << bits)
    assert budget.escape_bound(0, half, half, **options) == 1
    with pytest.raises(TypeError):
        budget.escape_bound(half, half, half, seed_bias_bits=100, algebraic_degree_sum=1.5)



def test_grinding_aware_sampling_budget():
    from prover.fpn_prover.runtime.streaming_witness import NI_GRIND_40

    half = Fraction(1, 2)
    options = dict(seed_bias_bits=128, algebraic_degree_sum=1 << 40, q_grind=1 << 64)
    assert NI_GRIND_40.escape_bound(half, half, half, **options) <= Fraction(1, 1 << 40)
    table = NI_GRIND_40.miss_table_by_sigma(q_grind=1 << 64)
    assert table[half] == Fraction(1, 1 << 41)
    assert table[Fraction(1, 36)] == 1
    assert HASH_GRADE_40.escape_bound(half, half, half, **options) == 1


ROOT = Path(__file__).resolve().parents[2]
RUST = ROOT / "core/target/release/fpn-verify"
KERNELS = ("ntt_rows", "mobius", "merkle_leaves", "merkle_layer", "fold4", "fraction_layer", "gkr_round", "halve")


class CountingEngine:
    """HostEngine proxy that counts every device-kernel entry point (one call = one kernel pass)."""

    def __init__(self, inner):
        self._inner = inner
        self.counts = Counter()

    def __getattr__(self, name):
        attr = getattr(self._inner, name)
        if name in KERNELS:
            def counted(*args, **kwargs):
                self.counts[name] += 1
                return attr(*args, **kwargs)
            return counted
        return attr


def _verify_both(art, pub=b""):
    """Rust `fpn-verify` AND detached pure-Python `fpn_verify_ref` (zero prover imports)."""
    assert RUST.is_file(), "Build fpn-verify with cargo build --release --bin fpn-verify"
    with tempfile.TemporaryDirectory() as td:
        (Path(td) / "p").write_bytes(art.container)
        (Path(td) / "d").write_bytes(art.desc)
        args = [str(Path(td) / "p"), "--circuit-desc", str(Path(td) / "d"),
                "--circuit-root", art.circuit_root.hex(), "--stmt-digest", art.stmt_digest.hex()]
        if pub:
            (Path(td) / "pub").write_bytes(pub)
            args += ["--public-inputs", str(Path(td) / "pub")]
        rs = subprocess.run([str(RUST), *args], capture_output=True, text=True)
        env = {k: v for k, v in __import__("os").environ.items() if k != "PYTHONPATH"}
        env.update(PYTHONPATH=str(ROOT / "verifier/python"), CUDA_VISIBLE_DEVICES="")
        py = subprocess.run([sys.executable, "-m", "fpn_verify_ref", *args], capture_output=True, text=True, env=env)
    return rs.stdout.strip(), py.stdout.strip()


def _blocks(art):
    return {art.container[o:o + 64] for o in range(128, len(art.container), 64)} - {bytes(64)}


def _small_instance(seed):
    """Small multi-phase Relation 2 v2 instance (range LogUp-GKR + challenge-dependent Phase-10 column)."""
    ctx = G.Ctx(True)
    sp = ctx.space("mp", [("x", 6)], padded=False)
    n = sp.content
    a_v = (np.arange(n, dtype=np.int64) * 3 + 1 + seed) % 32
    b_v = (np.arange(n, dtype=np.int64) * 5 + 2 + 7 * seed) % 32
    ca, cb = sp.col("a", a_v, phase=1), sp.col("b", b_v, phase=1)
    vy = ctx.cir.vec("mp.y", sp.nv, sp.content, phase=10, tail=0)
    vy.is_ext = True
    vy.vals = np.zeros((3, 1 << sp.nv), dtype=np.uint64)
    alpha = relation2.ChallengeAtom(phase=0, idx=0)
    sp.zero(Z.Ex.atom(Z.View(vy)) - ca.ex - Z.Ex.atom(alpha) * cb.ex, tag="mp_lincomb")
    lk = ctx.cir.lookups["mp_rng64"] = Z.Lookup("mp_rng64")
    lk.table = (6, [Z.Ex.atom(Z.IndexP(list(range(6)), 1))])
    lk.table_vals = [np.arange(64, dtype=np.int64)]
    lk.mult = ctx.cir.vec("mult:mp_rng64", 6, 64, phase=1, tail=0)
    for col, vals in ((ca, a_v), (cb, b_v)):
        ctx.cir.lookup("mp_rng64", sp.nv, [col.ex], sel=sp.sel(), vals=[vals], sel_vals=np.ones(n, dtype=np.int64))

    def fill(_cir, ch):
        arr = np.zeros((3, 1 << sp.nv), dtype=np.uint64)
        for i in range(n):
            arr[:, i] = hadd(hf(int(a_v[i])), hmul(ch[0][0], hf(int(b_v[i]))))
        vy.vals = arr

    return dict(cir=ctx.cir, phase_plan=[(1, 1, None), (10, 0, fill)], challenge_atoms={(0, 0): alpha},
                stmt_bytes=b"c4-batch-%d" % seed)


def test_batched_kernels_bit_exact_with_single_request_kernels():
    eng = HostEngine()
    rng = np.random.default_rng(7)
    B = 3
    cells = rng.integers(0, P, size=(B, 64, 3), dtype=np.uint64)
    codes = CE.encode_codeword_batch_dev(eng, cells)
    levels = CE.build_batched_coset_merkle_trees(eng, codes)
    rand3 = lambda: tuple(int(x) for x in rng.integers(0, P, 3, dtype=np.uint64))  # noqa: E731
    ra, rb = [rand3() for _ in range(B)], [rand3() for _ in range(B)]
    inv_om = pow(CE.root_of_unity(codes.shape[1]), P - 2, P)
    inv_iota = pow(CE.root_of_unity(4), P - 2, P)
    folded = CE.fold4_batch(eng, codes, inv_om, inv_iota, ra, rb)
    f, w = (rng.integers(0, P, size=(B, 64, 3), dtype=np.uint64) for _ in range(2))
    pairs, halves = CE.pair_sumcheck_terms_batch(np, f, w), CE.halve_batch(np, f, ra)
    cols = [rng.integers(0, P, size=(B, 32, 3), dtype=np.uint64) for _ in range(5)]
    rounds = CE.gkr_round_batch(np, cols, ra)
    leaves = rng.integers(0, P, size=(B, 16, 6), dtype=np.uint64)
    tree = CE.gkr_tree_batch(eng, leaves)
    pts = [[rand3() for _ in range(4)] for _ in range(B)]
    eqs = CE.eq_table_batch(np, pts)
    positions = [[0, 3, 7], [], [127, 2]]
    openings = CE._exec_commit_open(eng, list(zip(cells, positions)))
    for b in range(B):
        code, lv = CE.commit_pipeline_dev(eng, cells[b])
        root, rows, paths = openings[b]
        serial_rows, serial_siblings = CE.open_rows(eng, code, lv, positions[b])
        assert root == lv[-1][0].tobytes()
        np.testing.assert_array_equal(rows, serial_rows)
        assert paths == [[level[q].tobytes() for level in serial_siblings] for q in range(len(rows))]
        np.testing.assert_array_equal(codes[b], code)
        assert len(lv) == len(levels) and all(np.array_equal(x[b], y) for x, y in zip(levels, lv))
        np.testing.assert_array_equal(folded[b], eng.fold4(codes[b], inv_om, inv_iota, ra[b], rb[b]))
        assert pairs[b] == MP._pair_sumcheck_terms(None, f[b], w[b])
        np.testing.assert_array_equal(halves[b], MP._halve_vec(None, f[b], ra[b]))
        assert rounds[b] == MG._gkr_round_host([c[b] for c in cols], ra[b])
        assert all(np.array_equal(x[b], y) for x, y in zip(tree, CE.gkr_tree(eng, leaves[b])))
        np.testing.assert_array_equal(eqs[b], MG._eq_table_host(pts[b]))


def _run_batched(B):
    eng = CountingEngine(HostEngine())
    start = perf_counter()
    arts, stats = relation2.prove_relation2_multiphase_batched(
        [_small_instance(s) for s in range(B)], engine=eng, queries=128, gkr_masks=4, return_stats=True,
    )
    return arts, stats, eng.counts, perf_counter() - start


def _run_sequential(B):
    eng = CountingEngine(HostEngine())
    start = perf_counter()
    arts = []
    for s in range(B):
        inst = _small_instance(s)
        arts.append(relation2.prove_relation2_multiphase(
            inst.pop("cir"), inst.pop("phase_plan"), inst.pop("challenge_atoms"), inst.pop("stmt_bytes"),
            engine=eng, queries=128, gkr_masks=4,
        ))
    return arts, eng.counts, perf_counter() - start


def test_seeded_lockstep_matches_serial_proofs():
    eng = HostEngine()
    options = dict(engine=eng, queries=128, gkr_masks=4)
    batched = relation2.prove_relation2_multiphase_batched(
        [dict(_small_instance(i), rng=np.random.default_rng(i)) for i in range(2)], **options,
    )
    for i, art in enumerate(batched):
        serial = relation2.prove_relation2_multiphase(
            **_small_instance(i), rng=np.random.default_rng(i), **options,
        )
        assert art.container == serial.container


def test_packed_cells_supply_committed_tail_without_regeneration(monkeypatch):
    from prover.fpn_prover.backend import folded_engine as FE
    from prover.fpn_prover.backend.folded_vec import EphemeralSeedRng

    ctx = G.Ctx(True)
    vec = ctx.cir.vec("packed", 15, 64)
    vec.vals = np.arange(64, dtype=np.uint64)
    group = FE._commit_packed_group([(vec, 0)], 16, queries=128, engine=HostEngine())

    def regenerate(*_args):
        pytest.fail("Resident packed cells regenerated a blinding tail")

    monkeypatch.setattr(EphemeralSeedRng, "fill_fp3", regenerate)
    group.cells_fn = regenerate
    np.testing.assert_array_equal(vec.ext_gen(0, 1 << vec.nbits, False), group.get_cells()[:1 << vec.nbits].T)
    np.testing.assert_array_equal(vec.ext_gen(63, 67, False), group.get_cells()[63:67].T)


def test_true_vectorized_batch_kernel_passes_are_o1_in_b():
    """B = 1, 4, 8 lock-step batches: identical number of kernel passes per op (O(1) in B), every pass
    is B wide, while the serial baseline issues B x the passes. All B containers verify independently."""
    arts1, stats1, kern1, t1 = _run_batched(1)
    arts8, stats8, kern8, t8 = _run_batched(8)
    _, stats4, kern4, t4 = _run_batched(4)
    seq8, seq_kern8, ts8 = _run_sequential(8)
    _, seq_kern1, _ = _run_sequential(1)
    print(f"\n[C4] kernel passes B=1 {sum(kern1.values())} | batched B=4 {sum(kern4.values())} | "
          f"batched B=8 {sum(kern8.values())} | serial B=8 {sum(seq_kern8.values())}")
    print(f"[C4] rendezvous launches B=8: {stats8}")
    print(f"[C4] CPU wall time batched B=1 {t1:.2f}s B=4 {t4:.2f}s B=8 {t8:.2f}s | serial B=8 {ts8:.2f}s")
    assert kern8 == kern4 == kern1, (kern1, kern4, kern8)
    assert seq_kern8 == Counter({k: 8 * v for k, v in seq_kern1.items()})
    assert sum(kern8.values()) * 4 < sum(seq_kern8.values())
    for op in ("commit", "fold4", "merkle", "gkr_prove", "sumcheck", "pair_sc", "halve"):
        assert stats8[op]["launches"] == stats1[op]["launches"] == stats4[op]["launches"], op
        assert stats8[op]["calls"] == 8 * stats8[op]["launches"], op
        assert stats8[op]["max_width"] == 8, op
    assert len({a.circuit_root for a in (*arts1, *arts8, *seq8)}) == 1
    for art in arts8:
        assert len(art.container) == 8 * 1024 * 1024
        assert _verify_both(art) == ("VERIFIED", "VERIFIED")
    assert all(not (x & y) for x, y in combinations([_blocks(a) for a in arts8], 2))


def test_batched_proof_rejects_cross_request_transcript_splice():
    """Each container is bound to its own statement: swapping statement digests across a batch fails."""
    arts, _, _, _ = _run_batched(2)
    forged = relation2.Relation2Artifacts(
        container=arts[0].container, desc=arts[0].desc, circuit_root=arts[0].circuit_root,
        stmt_digest=arts[1].stmt_digest, body_used=arts[0].body_used, profile_name=arts[0].profile_name,
    )
    rs, py = _verify_both(forged)
    assert rs == py and rs.startswith("REJECTED")


class _Spool:
    def __init__(self):
        self.jobs = {}

    def submit(self, pid, job):
        self.jobs[pid] = pickle.dumps(job, protocol=pickle.HIGHEST_PROTOCOL)


def _pagestore_with_open_request(rid, n_tokens=40):
    from fpn_serve.capture.ports import CaptureLayout, CaptureOptions, CaptureTier, ModelDims
    from fpn_serve.capture.store import PageStore
    store = PageStore(CaptureLayout.build(ModelDims(2, 16, 2, 1, 8, 24), CaptureOptions(CaptureTier.FULL_NO_KV)))
    h = store.open_request(rid)
    h.append(bytes(range(256)) * (n_tokens * store.row_bytes // 256) + bytes(n_tokens * store.row_bytes % 256),
             list(range(n_tokens)))
    assert store.open_ids() == [rid] and store.bytes_stored > 0
    return store


def test_server_ni_commits_once_and_releases_before_spooling(monkeypatch):
    pytest.importorskip("torch")
    from threading import Lock
    from types import SimpleNamespace

    from integrations.vllm import fpn_vllm_server as SRV

    model, trace, _, stmt, _ = full_witness.build_synthetic_full_case(
        SMALL_ENV, seed=42, max_tokens_zero=True,
    )
    rid = "ni-server"
    store = _pagestore_with_open_request(rid)
    server = SRV.FpnV3VLLMServer.__new__(SRV.FpnV3VLLMServer)
    server.env, server.menv, server.model_com = SMALL_ENV, SMALL_ENV.menv, model
    server.sys_tokens = model.sys_tokens
    server.eos_id, server.tool_end_id = model.geom.eos_id, model.geom.tool_end_id
    server.default_challenge_mode = "ni"
    server._chal_lock, server._trace_lock = Lock(), Lock()
    server._shutting_down = False
    server.sess = SimpleNamespace(
        store=store, layout=None, _finish_queued=set(), scheduled={},
        sink=SimpleNamespace(finished={}, failed={}),
    )
    server._in_ram_rids = set()
    server.B_gpu = server.proj = None
    server._get_ni_model_com = lambda: model
    server._record_operator_metric = lambda _entry: None
    server.loop = SimpleNamespace(
        run=lambda *_args: (rid, None, [], store.handle(rid), 0),
        dec_post_gen=lambda: None, steps=1,
    )
    monkeypatch.setitem(sys.modules, "vllm", SimpleNamespace(SamplingParams=SimpleNamespace))
    monkeypatch.setattr(SRV, "PUBLIC_COT_ENVELOPE", 0)

    def unexpected_root_commit(*_args, **_kwargs):
        pytest.fail("NI issued a separate root-only trace commitment")

    server.commit_batcher = SimpleNamespace(submit=unexpected_root_commit)
    calls = []

    def unpack(*_args, **_kwargs):
        assert not server._trace_lock.locked()
        calls.append("unpack")
        return SimpleNamespace(raw_u16_mat=None)

    def commit(*_args, root_only, **_kwargs):
        assert server._trace_lock.locked() and root_only is False
        calls.append("commit")
        return trace

    class Spool(_Spool):
        def submit(self, pid, job):
            assert not server._trace_lock.locked()
            assert not store.open_ids() and store.bytes_stored == 0
            calls.append("spool")
            super().submit(pid, job)

    monkeypatch.setattr(SRV.PSB, "unpack_pagestore_raw_u16", unpack)
    monkeypatch.setattr(SRV.PSB, "build_unified_trace_from_pagestore", commit)
    server.spool = Spool()
    response = server.handle_generate({"prompt_token_ids": stmt.req_tokens, "max_tokens": 0})
    assert response["provable"] and calls == ["unpack", "commit", "spool"]
    job = pickle.loads(server.spool.jobs[response["proof_id"]])
    assert response["receipt"]["nonce_s"] == job["stmt"].expected_ni_nonce_s().hex()
    assert NI.job_witness_or_none(job, model) is not None


def test_ni_compact_slice_release_and_batched_llm_v3_proofs():
    """One-shot NI (`challenge_mode = 0`) requests + post-commit (`challenge_mode = 1`) requests proven as
    ONE lock-step `BatchProver` batch on the welded LLM v3 circuit; every container verifies in Rust +
    detached Python, and the NI path released its PageStore pages before proving started.

    Default B = 2 (host-emulation peak RSS is ~5.5 GB per request); set `FPN_C4_LLM_B=4..16` on a GPU host."""
    pytest.importorskip("torch")
    import os
    sys.path.insert(0, str(ROOT / "serve"))
    nb = int(os.environ.get("FPN_C4_LLM_B", "2"))
    requests, ni_jobs = [], []
    for seed in range(nb):
        mc, trace, dfa, stmt, witness = full_witness.build_synthetic_full_case(SMALL_ENV, seed=seed)
        if seed < (nb + 1) // 2:
            rid, pid = f"rid-{seed}", f"{seed:032x}"
            store, spool = _pagestore_with_open_request(rid), _Spool()
            builds = 0

            def build_trace():
                nonlocal builds
                builds += 1
                return trace

            job = NI.extract_ni_compact_job_and_release(
                proof_id=pid, env=SMALL_ENV, stmt=stmt, model_com=mc, trace_com=build_trace,
                dfa_tree=dfa, cot_tokens=witness.cot_tokens, stop_tokens=witness.stop_tokens,
                next_st_words=witness.next_st_words, store=store, runner_rid=rid, spool=spool,
            )
            assert builds == 1
            t_release = perf_counter()
            assert store.open_ids() == [] and store.bytes_stored == 0 and job.pages_trimmed >= 2
            assert job.stmt.challenge_mode == 0 and job.stmt.c_ext == b""
            assert job.stmt.spot_seed_bytes() == NI.ni_spot_seed(job.stmt) != stmt.spot_seed_bytes()
            assert job.stmt.c_pre() != stmt.c_pre()
            assert job.job_bytes < 3 << 20 and len(spool.jobs[pid]) == job.job_bytes
            assert job.receipt["challenge_mode"] == 0 and job.receipt["c_pre"] == job.stmt.c_pre().hex()
            from dataclasses import replace

            assert job.receipt["nonce_s"] == job.stmt.expected_ni_nonce_s().hex()
            forged = replace(job.stmt, nonce_s=bytes(32))
            for reject in (forged.canonical_bytes, lambda: NI.ni_spot_seed(forged),
                           lambda: NI.build_ni_receipt(pid, forged)):
                with pytest.raises(ValueError, match="deterministic trace-bound nonce_s"):
                    reject()
            restored = pickle.loads(spool.jobs[pid])
            with pytest.raises(ValueError, match="needs the model commitment"):
                NI.job_witness_or_none(restored)
            rebuilt = NI.job_witness_or_none(restored, mc)
            assert_equal(rebuilt.__dict__, job.wit.__dict__)          # exact re-opening of static-model leaves
            print(f"\n[C4-NI] compact job {job.job_bytes:,} B, extract {job.extract_s:.3f}s, "
                  f"pages trimmed {job.pages_trimmed}, store open_ids -> {store.open_ids()}")
            requests.append((restored["stmt"], rebuilt))
            ni_jobs.append(t_release)
        else:
            assert NI.resolve_challenge_mode({"mode": "post_commit"}) == 1
            requests.append((stmt, witness))
    assert NI.resolve_challenge_mode({"mode": "ni"}) == 0
    eng = CountingEngine(CE.CudaEngine() if os.environ.get("FPN_GPU") == "1" else HostEngine())
    prover = BatchProver(SMALL_ENV, engine=eng)
    start = perf_counter()
    artifacts = prover.prove_batch(requests)
    print(f"[C4] llm_v3 lock-step B={nb} batch {perf_counter() - start:.1f}s | kernels {dict(eng.counts)}")
    print(f"[C4] rendezvous {prover.last_stats}")
    bad = {op: st for op, st in prover.last_stats.items() if st["max_width"] != nb}
    assert not bad, bad
    # Every op ran nb-wide at least once (above); memory-driven sub-batching (device budget left by earlier tests)
    # may split a group into narrower passes, but never down to one launch per request.
    bad = {op: st for op, st in prover.last_stats.items() if nb > 1 and st["launches"] >= st["calls"]}
    assert not bad, bad
    for (stmt, _), art in zip(requests, artifacts, strict=True):
        assert art.desc == prover.expected_desc and art.circuit_root == prover.expected_circuit_root
        assert len(art.container) == 8 * 1024 * 1024
        ok, message, _, _ = llm_v3.verify_llm_v3_dual(
            art, stmt, expected_desc=prover.expected_desc, expected_circuit_root=prover.expected_circuit_root,
            rust_bin=RUST,
        )
        assert ok, message
    assert all(not (x & y) for x, y in combinations([_blocks(a) for a in artifacts], 2))


def test_device_budget_sub_batching_keeps_proofs_valid(monkeypatch):
    """A tight `FPN_BATCH_VRAM_BYTES` splits wide groups into narrower passes without changing any proof."""
    monkeypatch.setenv("FPN_BATCH_VRAM_BYTES", "1")
    arts, stats, _, _ = _run_batched(3)
    for op in ("commit", "merkle", "fold4", "pair_sc", "halve"):
        assert stats[op]["launches"] == stats[op]["calls"], op
    assert stats["sumcheck"]["max_width"] == 3 and stats["gkr_prove"]["max_width"] == 3
    for art in arts:
        assert _verify_both(art) == ("VERIFIED", "VERIFIED")


class _NumpyKernelEngine:
    """Executes the CUDA `gkr_round_terms` / `basefold_round_terms` kernel contracts in NumPy so the GPU
    fused segmented-reduction layout (`*_batch_fused`) is checked on CPU."""

    cp = np

    def __init__(self):
        ops = CE._base_ops(np)

        def lerp(c, t):
            c0, c1 = CE._c3(np, c[0::2]), CE._c3(np, c[1::2])
            d = CE._e_sub(ops, c1, c0)
            out = c0
            for _ in range(t):
                out = CE._e_add(ops, out, d)
            return out

        def gkr(_g, _b, args):
            *cols, alpha, terms, pairs = args
            al = tuple(np.full(int(pairs), x, dtype=np.uint64) for x in alpha)
            for t in range(4):
                w, nl, dl, nr, dr = (lerp(c, t) for c in cols)
                num = CE._e_add(ops, CE._e_mul(ops, nl, dr), CE._e_mul(ops, nr, dl))
                comb = CE._e_add(ops, num, CE._e_mul(ops, CE._e_mul(ops, dl, dr), al))
                terms[t * int(pairs):(t + 1) * int(pairs)] = np.stack(CE._e_mul(ops, w, comb), axis=-1)

        def basefold(_g, _b, args):
            f, w, terms, pairs = args
            for t in range(3):
                terms[t * int(pairs):(t + 1) * int(pairs)] = np.stack(
                    CE._e_mul(ops, lerp(f, t), lerp(w, t)), axis=-1)

        self.k = {"gkr_round_terms": gkr, "basefold_round_terms": basefold}

    @staticmethod
    def _grid(n, rows=1):
        return (n, rows), (1,)


def test_gpu_fused_segmented_round_layout_matches_reference():
    rng = np.random.default_rng(11)
    B = 3
    eng = _NumpyKernelEngine()
    cols = [rng.integers(0, P, size=(B, 32, 3), dtype=np.uint64) for _ in range(5)]
    alphas = [tuple(int(x) for x in rng.integers(0, P, 3, dtype=np.uint64)) for _ in range(B)]
    assert CE.gkr_round_batch_fused(eng, cols, alphas) == CE.gkr_round_batch(np, cols, alphas)
    f, w = (rng.integers(0, P, size=(B, 64, 3), dtype=np.uint64) for _ in range(2))
    assert CE.pair_sumcheck_terms_batch_fused(eng, f, w) == CE.pair_sumcheck_terms_batch(np, f, w)
