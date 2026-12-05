# SPDX-License-Identifier: Apache-2.0
"""v2.1 online-capture R1 / R2 / R4 tests (``serve/fpn_serve/capture``).

* R1 -- registered page arena + direct page DMA: captured pages are bit-identical to the legacy slab + copy path, no
  full-page ``_copy_into_pooled`` copy remains, a mispredicted page phase / overflow fails closed, arena pages are
  never leaked.
* R2 -- doorbell wake-up: the sink no longer re-takes the GIL every 100 us while a DMA is in flight; graceful stop and
  fault propagation are unchanged; the native ``sem_post`` callback really wakes a GIL-free waiter (Linux).
* R4 -- side-stream tap fork plan: learned on the first forward, never pended across attention or pair->pair, joined at
  the end of the forward; a diverging forward disables it and raises the violation flag.
* GPU (skipped without CUDA): synthetic multi-layer forward with in-place residual updates, captured in a CUDA graph,
  legacy vs R1+R2+R4 pages byte-identical; ``ctl[2]`` overflow flag still raised from forked taps.

``python tests/unit/test_capture_r1_r2_r4.py --bench <mode>`` runs the synthetic 36-layer CUDA-graph tap + DMA
micro-benchmark for one mode (``legacy`` / ``r1`` / ``r2`` / ``r4`` / ``all``) and prints one JSON line.
"""
from __future__ import annotations

import ctypes
import dataclasses
import hashlib
import json
import struct
import sys
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT / "serve") not in sys.path:
    sys.path.insert(0, str(ROOT / "serve"))

from fpn_serve.capture import (  # noqa: E402
    CaptureConfig, CaptureLayout, CaptureOptions, CaptureSession, CaptureTier, ModelDims, PageStore, Segment,
    SinkFaultedError, StagingRing, StepRecord,
)
from fpn_serve.capture.kernels import TapLauncher  # noqa: E402
from fpn_serve.capture.native import HostDoorbell, PyDoorbell, make_doorbell  # noqa: E402
from fpn_serve.capture.ring import CpuRingBackend, _ReadyRead  # noqa: E402
from fpn_serve.capture.sink import AsyncDmaSink  # noqa: E402

try:
    import numpy  # noqa: F401
    HAVE_NUMPY = True
except ImportError:  # pragma: no cover
    HAVE_NUMPY = False

TINY = ModelDims(n_layers=2, d_model=64, n_q_heads=2, n_kv_heads=1, head_dim=32, d_ff=96, name="tiny")
LINUX = sys.platform.startswith("linux")


def _tok(rid: str, pos: int) -> int:
    return int.from_bytes(hashlib.blake2b(f"{rid}:{pos}".encode(), digest_size=4).digest(), "little") % 50000


def _row(rid: str, pos: int, rb: int) -> bytes:
    seed = hashlib.blake2b(f"row:{rid}:{pos}".encode(), digest_size=32).digest()
    return (seed * (rb // 32 + 1))[:rb]


class _Workload:
    """A deterministic mixed prefill / decode / prefix-hit workload replayed into any CPU session."""

    def __init__(self, sess: CaptureSession) -> None:
        self.s = sess
        self.rb = sess.layout.stride_bytes
        self.pos: dict[str, int] = {}
        self.tokens: dict[str, list[int]] = {}
        self.alias: dict[str, str] = {}

    def register(self, rid: str, prefix_of: str = "", n_prefix: int = 0) -> None:
        src = prefix_of or rid
        self.alias[rid] = src
        toks = [_tok(src, p) for p in range(n_prefix)]
        self.tokens[rid] = toks
        self.pos[rid] = n_prefix
        self.s.register_request(rid, toks)

    def step(self, items: list[tuple[str, int]]) -> bool:
        segs, rows = [], []
        for rid, n in items:
            p0 = self.pos[rid]
            toks = [_tok(rid, p) for p in range(p0, p0 + n)]
            segs.append((rid, toks))
            rows += [_row(rid, p, self.rb) for p in range(p0, p0 + n)]
            self.tokens[rid] += toks
            self.pos[rid] = p0 + n
        return self.s.step_cpu(segs, b"".join(rows))

    def run_default(self) -> None:
        s = self.s
        self.register("r0")
        self.register("r1")
        self.register("r2")
        self.step([("r0", 37), ("r1", 5)])
        self.step([("r1", 40), ("r2", 64)])
        for _ in range(20):
            self.step([("r0", 1), ("r1", 1), ("r2", 1)])
        s.sink.flush()
        self.register("r3", prefix_of="r0", n_prefix=32)       # prefix hit on r0's first two pages
        self.step([("r3", 50), ("r2", 33)])
        self.step([("r0", 16), ("r1", 17), ("r3", 3)])

    def pages(self) -> dict[str, object]:
        res = self.s.settle()
        out: dict[str, object] = {}
        for rid in sorted(self.tokens):
            ref = res[rid]
            h = self.s.store.handle(rid)
            if isinstance(ref, str):
                out[rid] = ("failed", ref, h.poison_reason if h else None)
            else:
                out[rid] = (ref, list(h.iter_verified_pages(self.tokens[rid])))
        return out


def _cpu_session(*, r1: bool, r2: bool = False, arena_pages: int = 96, chunk_rows: int = 24,
                 ring_mib: int = 1) -> CaptureSession:
    cfg = CaptureConfig(tier=CaptureTier.FULL_NO_KV, ring_mib=ring_mib, max_batched_tokens=128, copy_workers=1,
                        pinned_page_pool=r1, zero_gil_doorbell=r2)
    s = CaptureSession.create(TINY, cfg, backend="cpu")
    s.sink.chunk_rows = chunk_rows                                  # force pages to straddle DMA chunks
    if r1 and arena_pages:
        s.store.build_page_arena(arena_pages)
    return s


def _count_full_copies(store: PageStore) -> list[int]:
    calls: list[int] = []
    orig = store._copy_into_pooled
    pb = store._full_page_bytes

    def counting(buf):
        if len(buf) == pb:
            calls.append(1)
        return orig(buf)

    store._copy_into_pooled = counting
    return calls


@unittest.skipUnless(HAVE_NUMPY, "R1 pooled pages need numpy")
class R1DirectPageTests(unittest.TestCase):
    def _run(self, **kw):
        s = _cpu_session(**kw)
        copies = _count_full_copies(s.store)
        w = _Workload(s)
        w.run_default()
        return s, w.pages(), copies

    def test_direct_pages_bit_identical_to_legacy_slab_copy(self) -> None:
        s_old, ref, copies_old = self._run(r1=False)
        s_new, got, copies_new = self._run(r1=True)
        self.assertTrue(s_new.store.direct_pages_ready)
        self.assertFalse(s_old.store.direct_pages_ready)
        self.assertEqual(set(ref), {"r0", "r1", "r2", "r3"})
        for rid in ref:
            self.assertNotEqual(ref[rid][0], "failed", ref[rid])
            self.assertEqual(ref[rid], got[rid], rid)               # TraceRef + every (hash, n, rows) byte-identical
        self.assertGreater(s_new.sink.stats["direct_pages"], 4)
        self.assertEqual(s_old.sink.stats["direct_pages"], 0)
        self.assertGreater(len(copies_old), 4)                      # legacy: second memcpy per sealed slab page
        self.assertEqual(len(copies_new), 0, "R1 must not memcpy any full page out of the DMA slab")
        self.assertEqual(s_new.sink.stats["direct_phase_mismatch"], 0)

    def test_arena_exhaustion_falls_back_to_slab_bit_identically(self) -> None:
        _, ref, _ = self._run(r1=False)
        s, got, _ = self._run(r1=True, arena_pages=3)
        self.assertEqual(ref, got)
        self.assertGreater(s.sink.stats["direct_pages"], 0)
        self.assertLessEqual(s.sink.stats["direct_pages"], 3 + 2)    # recycled tails may re-feed the pool

    def test_no_chunking_and_single_chunk_paths(self) -> None:
        _, ref, _ = self._run(r1=False, chunk_rows=1 << 20)
        _, got, _ = self._run(r1=True, chunk_rows=1 << 20)
        self.assertEqual(ref, got)

    def test_mispredicted_phase_poisons_only_that_request(self) -> None:
        s = _cpu_session(r1=True)
        w = _Workload(s)
        w.register("a")
        w.register("b")
        w.step([("a", 3), ("b", 3)])
        s.sink.flush()
        rb = s.layout.stride_bytes
        step = s.begin_step([("a", [_tok("a", p) for p in range(3, 40)]), ("b", [_tok("b", p) for p in range(3, 40)])])
        segs = tuple(dataclasses.replace(g, page_phase=0) if g.request_id == "a" else g for g in step.record.segments)
        rows = b"".join([_row("a", p, rb) for p in range(3, 40)] + [_row("b", p, rb) for p in range(3, 40)])
        s.ring.publish(step.span, rows)
        s.sink.submit(StepRecord(step.span, segs))
        pool_before = len(s.store._pin_pool)
        s.sink.flush()
        ha, hb = s.store.handle("a"), s.store.handle("b")
        self.assertEqual(ha.state, ha.POISONED)
        self.assertIn("phase mismatch", ha.poison_reason)
        self.assertEqual(hb.state, hb.OPEN)
        self.assertEqual(s.sink.stats["direct_phase_mismatch"], 1)
        res = s.settle()
        self.assertIsInstance(res["a"], str)                        # never finished -> never proven
        self.assertNotIsInstance(res["b"], str)
        # a's direct page went back to the pool; b keeps its direct page, b's tail buffer came back at finish()
        self.assertEqual(len(s.store._pin_pool), pool_before - 1)

    def test_overflow_lost_records_fail_closed_and_return_arena_pages(self) -> None:
        for r1 in (False, True):
            s = _cpu_session(r1=r1, ring_mib=1)
            rb = s.layout.stride_bytes
            cap = s.ring.capacity_rows
            s.register_request("x")
            n = min(64, cap // 2)
            step = s.begin_step([("x", [_tok("x", p) for p in range(n)])])
            s.ring.publish(step.span, b"".join(_row("x", p, rb) for p in range(n)))
            s.sink.submit(step.record)
            # a graph replay that clobbers the undrained rows regardless (GPU semantics): poison_on_overflow
            s.ring.reserve(cap, poison_on_overflow=True)
            pool0 = len(s.store._pin_pool) if r1 else 0
            s.sink.flush()
            h = s.store.handle("x")
            self.assertEqual(h.state, h.POISONED, f"r1={r1}")
            self.assertIn("overflow", h.poison_reason)
            if r1:
                self.assertEqual(len(s.store._pin_pool), pool0)     # nothing planned into a lost read is leaked

    def test_registration_failure_keeps_legacy_path(self) -> None:
        store = PageStore(CaptureLayout.build(TINY, CaptureOptions()))
        store.build_page_arena(4)
        self.assertFalse(store.register_pool(lambda p, n: 1, lambda p: 0))
        self.assertFalse(store.direct_pages_ready)
        seen = []
        self.assertTrue(store.register_pool(lambda p, n: seen.append((p, n)) or 0, lambda p: seen.append(("u", p))))
        self.assertTrue(store.direct_pages_ready)
        self.assertEqual(seen[0][1], 4 * store._full_page_bytes)    # exactly one registration of the whole arena
        store.close()
        self.assertEqual(seen[-1][0], "u")
        page = store._pin_pool[-1]
        self.assertTrue(store.is_pinned_buffer(page))


class _DelayedBackend(CpuRingBackend):
    """CPU ring whose reads complete ``delay_s`` later on a timer thread that rings the attached doorbell (= the
    ``cudaLaunchHostFunc`` callback of the CUDA backend)."""

    delay_s = 0.25

    def __init__(self, *a, **k) -> None:
        super().__init__(*a, **k)
        self.db = None
        self.doorbell_attached = False

    def attach_doorbell(self, db) -> bool:
        self.db, self.doorbell_attached = db, True
        return True

    def read_async(self, span, after=None, direct=None):
        data = super().read_async(span, after, direct).take()
        be = self

        class _Late(_ReadyRead):
            ok = False

            def done(self) -> bool:
                return self.ok

        r = _Late(data)

        def fire() -> None:
            r.ok = True
            if be.db is not None:
                be.db.ring()

        threading.Timer(self.delay_s, fire).start()
        return r


class R2DoorbellTests(unittest.TestCase):
    def _pumps_while_dma_in_flight(self, wake_mode: str) -> tuple[int, AsyncDmaSink]:
        lay = CaptureLayout.build(TINY, CaptureOptions())
        ring = StagingRing(_DelayedBackend(256, lay.row_u16))
        store = PageStore(lay)
        sink = AsyncDmaSink(ring, store, wake_mode=wake_mode, copy_workers=1)
        store.open_request("a")
        span = ring.reserve(16)
        ring.publish(span, b"".join(_row("a", p, lay.stride_bytes) for p in range(16)))
        sink.start()
        p0 = sink.stats["pumps"]
        t0 = time.monotonic()
        sink.submit(StepRecord(span, (Segment("a", 0, 16, tuple(_tok("a", p) for p in range(16))),), None, ("a",)))
        sink.flush(5.0)
        dt = time.monotonic() - t0
        pumps = sink.stats["pumps"] - p0
        sink.stop()
        self.assertIn("a", sink.finished)
        self.assertGreaterEqual(dt, _DelayedBackend.delay_s * 0.9)
        return pumps, sink

    def test_doorbell_replaces_10khz_polling(self) -> None:
        polls, _ = self._pumps_while_dma_in_flight("poll")
        rings, sink = self._pumps_while_dma_in_flight("doorbell")
        # legacy: one GIL-taking pump per ~100 us for 250 ms; doorbell: submit + completion (+ 20 ms safety net)
        self.assertGreater(polls, 200, polls)
        self.assertLess(rings, 25, rings)
        self.assertTrue(sink._device_notifies)

    def test_idle_sink_sleeps_until_submit_and_stops_promptly(self) -> None:
        s = _cpu_session(r1=False, r2=True)
        w = _Workload(s)
        w.register("a")
        s.sink.start()
        w.step([("a", 20)])
        s.sink.flush()
        time.sleep(0.05)
        p0 = s.sink.stats["pumps"]
        time.sleep(0.3)
        self.assertLessEqual(s.sink.stats["pumps"] - p0, 1)        # no wake-ups at all while idle
        w.step([("a", 5)])
        s.sink.flush()
        t0 = time.monotonic()
        s.close()
        self.assertLess(time.monotonic() - t0, 1.0)
        self.assertIsNone(s.sink._thread)

    def test_fault_still_fails_closed_with_doorbell(self) -> None:
        s = _cpu_session(r1=True, r2=True)
        w = _Workload(s)
        w.register("a")

        def boom(*a, **k):
            raise RuntimeError("injected sink fault")

        s.sink._finish_record = boom
        s.sink.start()
        w.step([("a", 20)])
        deadline = time.monotonic() + 5
        while s.sink.fault is None and time.monotonic() < deadline:
            time.sleep(0.01)
        self.assertIsNotNone(s.sink.fault)
        with self.assertRaises(SinkFaultedError):
            w.step([("a", 1)])
        self.assertEqual(s.store.handle("a").state, "poisoned")
        s.sink.stop()

    def test_make_doorbell_fallback_and_wait(self) -> None:
        db = PyDoorbell()
        threading.Timer(0.05, db.ring).start()
        self.assertTrue(db.wait(2.0))
        self.assertFalse(db.wait(0.01))
        self.assertIsInstance(make_doorbell(native=False), PyDoorbell)

    @unittest.skipUnless(LINUX, "POSIX semaphore doorbell is Linux-only")
    def test_native_sem_post_callback_wakes_gil_free_waiter(self) -> None:
        db = HostDoorbell()
        self.assertTrue(db.native and db.post_fn and db.sem_ptr)
        # Invoke the raw sem_post pointer exactly like cudaLaunchHostFunc does: void (*)(void*) with userData.
        cb = ctypes.CFUNCTYPE(None, ctypes.c_void_p)(db.post_fn)
        threading.Timer(0.05, cb, args=(db.sem_ptr,)).start()
        t0 = time.monotonic()
        self.assertTrue(db.wait(2.0))
        self.assertLess(time.monotonic() - t0, 1.0)
        # the waiter released the GIL: another Python thread made progress during the wait
        counter = [0]
        stop = [False]

        def spin() -> None:
            while not stop[0]:
                counter[0] += 1

        t = threading.Thread(target=spin)
        t.start()
        self.assertFalse(db.wait(0.1))
        stop[0] = True
        t.join()
        self.assertGreater(counter[0], 1000)


# ======================================================================================================= R4 (no GPU)
class _FakeForkBackend:
    def __init__(self) -> None:
        self.buf = self.ctl = None
        self.capacity_rows = 1
        self.tap_stream = object()
        self.events: list[str] = []
        self.pending = False

    def fork_allowed(self) -> bool:
        return True

    def fork_tap(self, fn, sources) -> None:
        self.events.append("fork")
        fn()
        self.pending = True

    def join_taps(self) -> None:
        if self.pending:
            self.events.append("join")
            self.pending = False

    def mark_violation(self) -> None:
        self.events.append("violation")


class _LogLauncher(TapLauncher):
    def __init__(self, backend, slots) -> None:      # no kernel compile: only the R4 plan logic is under test
        self.backend = backend
        self.ext = self.k = None
        self.ctx_id = 0
        self.log: list[str] = []
        self._r4_init(slots)

    def _tap_port_impl(self, x, slot):
        self.log.append(slot.kind)

    def _tap_residual_and_norm_impl(self, res, res_slot, nrm, nrm_slot):
        self.log.append(res_slot.kind)

    def _tap_attn_no_kv_impl(self, q, o, lse, q_slot, o_slot, lse_slot):
        self.log.append("q")


def _forward(ln: TapLauncher, lay: CaptureLayout, skip_act_layer: int = -1) -> None:
    sl = lay.slot
    for L in range(lay.dims.n_layers):
        ln.tap_residual_and_norm(None, sl("h_in", L), None, sl("x_attn", L))
        ln.tap_attn_no_kv(None, None, None, sl("q", L), sl("o", L), sl("lse", L))
        ln.tap_residual_and_norm(None, sl("h_mid", L), None, sl("x_mlp", L))
        if L != skip_act_layer:
            ln.tap_port(None, sl("a", L))
    n = lay.dims.n_layers
    ln.tap_residual_and_norm(None, sl("h_L", n), None, sl("x_f", n))


class R4ForkPlanTests(unittest.TestCase):
    def setUp(self) -> None:
        self.lay = CaptureLayout.build(ModelDims(3, 64, 2, 1, 32, 96), CaptureOptions())
        self.be = _FakeForkBackend()
        self.ln = _LogLauncher(self.be, self.lay.slots)

    def test_learn_then_fork_only_safe_positions(self) -> None:
        _forward(self.ln, self.lay)
        self.assertEqual(self.be.events, [])                         # forward 1: learning, all serial
        self.assertEqual(self.ln._r4_seq, ("pair", "attn", "pair", "port") * 3 + ("pair",))
        _forward(self.ln, self.lay)
        st = self.ln.r4_stats
        self.assertEqual(st["forked"], 2 * 3)                       # h_mid/x_mlp pair + act per layer
        self.assertEqual(self.be.events.count("fork"), 6)
        self.assertEqual(self.be.events.count("join"), 6)            # every fork joined, the last one before forward end
        self.assertFalse(self.be.pending)
        self.assertEqual(st["forwards"], 2)
        self.assertEqual(self.ln.log, (["h_in", "q", "h_mid", "a"] * 3 + ["h_L"]) * 2)   # order preserved

    def test_divergence_with_pending_pair_raises_violation_and_disables(self) -> None:
        _forward(self.ln, self.lay)
        _forward(self.ln, self.lay, skip_act_layer=1)               # pair(h_mid) forked, next is a pair, not 'a'
        self.assertIn("violation", self.be.events)
        self.assertEqual(self.ln.r4_stats["hazards"], 1)
        self.assertFalse(self.ln.r4)
        self.assertIsNotNone(self.ln.r4_disabled)
        n = len(self.be.events)
        _forward(self.ln, self.lay)
        self.assertEqual(len(self.be.events), n)                    # disabled: serial from now on

    def test_incomplete_coverage_never_freezes_a_plan(self) -> None:
        sl = self.lay.slot
        for _ in range(5):
            self.ln.tap_residual_and_norm(None, sl("h_mid", 0), None, sl("x_mlp", 0))
            self.ln.tap_port(None, sl("a", 0))
        self.assertIsNone(self.ln._r4_seq)
        self.assertEqual(self.be.events, [])

    def test_backend_without_side_stream_is_plain_serial(self) -> None:
        be = _FakeForkBackend()
        be.tap_stream = None
        ln = _LogLauncher(be, self.lay.slots)
        for _ in range(3):
            _forward(ln, self.lay)
        self.assertEqual(be.events, [])
        self.assertFalse(ln.r4)


# ============================================================================================================== GPU
def _cuda_ok() -> bool:
    try:
        import torch
        return bool(torch.cuda.is_available())
    except Exception:  # noqa: BLE001
        return False


class _SynthModel:
    """Decoder-shaped synthetic forward that taps in the vLLM plugin's order and updates the residual IN PLACE
    (fused add+RMSNorm semantics), so a wrongly pended fork would read overwritten sources."""

    def __init__(self, lay: CaptureLayout, launcher, n_max: int, seed: int = 0) -> None:
        import torch

        d = lay.dims
        g = torch.Generator(device="cpu").manual_seed(seed)
        dev, bf = "cuda", torch.bfloat16

        def w(i, o):
            return (torch.randn(i, o, generator=g) / i ** 0.5).to(dev, bf)

        D, Q, A = d.d_model, d.q_width, d.layer_act_width(0)
        self.wq, self.wo, self.wg, self.wu, self.wd = w(D, Q), w(Q, D), w(D, A), w(D, A), w(A, D)
        self.lay, self.ln, self.nq = lay, launcher, d.n_q_heads
        self.x = torch.zeros(n_max, D, device=dev, dtype=bf)

    @staticmethod
    def _rms(t):
        import torch
        return (t.float() * torch.rsqrt(t.float().pow(2).mean(-1, keepdim=True) + 1e-6)).to(t.dtype)

    def forward(self) -> None:
        import torch

        sl, ln, lay = self.lay.slot, self.ln, self.lay
        res = self.x.clone()
        h = torch.zeros_like(res)
        for L in range(lay.dims.n_layers):
            res.add_(h)                                              # in-place residual update (fused add+norm)
            xa = self._rms(res)
            ln.tap_residual_and_norm(res, sl("h_in", L), xa, sl("x_attn", L))
            q = xa @ self.wq
            o = torch.tanh(q)
            lse = q.float().view(q.shape[0], self.nq, -1).logsumexp(-1).t().contiguous()
            ln.tap_attn_no_kv(q, o, lse, sl("q", L), sl("o", L), sl("lse", L))
            res.add_(o @ self.wo)                                    # in place again: h_in source overwritten
            xm = self._rms(res)
            ln.tap_residual_and_norm(res, sl("h_mid", L), xm, sl("x_mlp", L))
            a = torch.nn.functional.silu(xm @ self.wg) * (xm @ self.wu)
            ln.tap_port(a, sl("a", L))
            h = a @ self.wd
        res.add_(h)
        n = lay.dims.n_layers
        ln.tap_residual_and_norm(res, sl("h_L", n), self._rms(res), sl("x_f", n))


def run_gpu_capture(dims: ModelDims, *, r1: bool, r2: bool, r4: bool, plan, n_max: int, page_store_mib=None,
                    ring_mib: int = 64, arena_pages: int = 0, python_work_s: float = 0.0, seed: int = 0) -> dict:
    """Drive ``plan`` = list of steps ``[(rid, n_rows)]`` through a CUDA-graph forward + capture session."""
    import torch

    from fpn_serve.capture.native import cudart
    from fpn_serve.capture.ring import Span

    cfg = CaptureConfig(tier=CaptureTier.FULL_NO_KV, ring_mib=ring_mib, max_batched_tokens=n_max,
                        page_store_mib=page_store_mib, pinned_page_pool=r1, zero_gil_doorbell=r2,
                        side_stream_taps=r4, copy_workers=4)
    sess = CaptureSession.create(dims, cfg, backend="cuda")
    if r1 and arena_pages and sess.store._arena is None:
        sess.store.build_page_arena(arena_pages, sess.sink._copy_pool)
        rt = cudart()
        if rt is not None:
            sess.store.register_pool(rt.host_register, rt.host_unregister)
    be = sess.ring.backend
    lay = sess.layout
    ln = TapLauncher(be, lay.row_u16, lay.slots)
    model = _SynthModel(lay, ln, n_max, seed)
    gen = torch.Generator(device="cpu").manual_seed(1234 + seed)
    D = dims.d_model
    be.begin_step(Span(sess.ring.write_wp, 0), 0)
    model.forward()                                                  # eager warm-up = R4 learning forward
    torch.cuda.current_stream().synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        model.forward()
    torch.cuda.current_stream().synchronize()
    sess.sink.start()
    steps_t, work_t = [], []
    t_cpu0, t_all0 = time.process_time(), time.perf_counter()
    for items in plan:
        segs = []
        for rid, n in items:
            if rid not in sess.scheduled and sess.store.handle(rid) is None:
                sess.register_request(rid)
            p0 = sess.scheduled.get(rid, 0)
            segs.append((rid, [_tok(rid, p) for p in range(p0, p0 + n)]))
        n_rows = sum(n for _, n in items)
        xin = torch.randn(n_rows, D, generator=gen).to(torch.bfloat16)
        t0 = time.perf_counter()
        while sess.ring.free_rows < n_rows:                          # capture backpressure (counted in the step time)
            time.sleep(0.0002)
        step = sess.begin_step(segs)
        assert step is not None, "ring overflow in the benchmark plan"
        be.begin_step(step.span, step.span.n_rows)
        model.x[:n_rows].copy_(xin, non_blocking=True)
        g.replay()
        sess.end_step(step, be.end_step())
        if python_work_s:                                            # engine-side Python (scheduler / detokenize)
            tw = time.perf_counter()
            k = 0
            while time.perf_counter() - tw < python_work_s:
                k += sum(range(200))
            work_t.append(time.perf_counter() - tw)
        torch.cuda.current_stream().synchronize()                    # engine waits for sampled tokens each step
        steps_t.append(time.perf_counter() - t0)
    t_sub = time.perf_counter()
    res = sess.settle(300.0)
    t_end = time.perf_counter()
    cpu = time.process_time() - t_cpu0
    digest = hashlib.blake2b(digest_size=16)
    n_pages = 0
    for rid in sorted(res):
        ref = res[rid]
        assert not isinstance(ref, str), (rid, ref)
        h = sess.store.handle(rid)
        toks = [_tok(rid, p) for p in range(ref.n_tokens)]
        for key, n, rows in h.iter_verified_page_views(toks):
            digest.update(key)
            digest.update(struct.pack("<I", n))
            digest.update(rows)
            n_pages += 1
    torch.cuda.current_stream().synchronize()
    ctl = be.ctl.cpu().tolist()
    out = dict(
        digest=digest.hexdigest(), n_pages=n_pages, ctl_flag=ctl[2],
        step_ms_mean=1e3 * sum(steps_t) / len(steps_t), step_ms_median=1e3 * sorted(steps_t)[len(steps_t) // 2],
        steps_wall_s=t_sub - t_all0, drain_tail_s=t_end - t_sub, total_s=t_end - t_all0, process_cpu_s=cpu,
        py_work_ms_mean=(1e3 * sum(work_t) / len(work_t)) if work_t else 0.0,
        sink=dict(sess.sink.stats), direct_ready=sess.store.direct_pages_ready,
        registered=sess.store.pool_registered, doorbell=bool(getattr(be, "doorbell_attached", False)),
        r4=dict(ln.r4_stats, disabled=ln.r4_disabled),
    )
    out["_graph"], out["_sess"], out["_model"], out["_launcher"] = g, sess, model, ln
    return out


def graph_replay_ms(res: dict, n_valid: int, iters: int = 200) -> float:
    """Pure GPU time of one captured forward (taps included) with ``n_valid`` live rows: isolates R4."""
    import torch

    from fpn_serve.capture.ring import Span

    sess, g = res["_sess"], res["_graph"]
    be = sess.ring.backend
    be.begin_step(Span(sess.ring.write_wp, 0), n_valid)              # rows past write_wp: never read by the host
    for _ in range(10):
        g.replay()
    e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    e0.record()
    for _ in range(iters):
        g.replay()
    e1.record()
    e1.synchronize()
    be.end_step()
    return e0.elapsed_time(e1) / iters


def _close(res: dict) -> None:
    res["_launcher"].close()
    res["_sess"].close()


@unittest.skipUnless(_cuda_ok() and HAVE_NUMPY, "needs a CUDA device")
class GpuR1R2R4Tests(unittest.TestCase):
    DIMS = ModelDims(n_layers=4, d_model=256, n_q_heads=4, n_kv_heads=2, head_dim=64, d_ff=512, name="synth4")
    PLAN = [[("r0", 40), ("r1", 21)], [("r2", 64)]] + [[("r0", 1), ("r1", 1), ("r2", 1)]] * 20 + [[("r1", 33), ("r0", 2)]]

    def _run(self, **kw) -> dict:
        r = run_gpu_capture(self.DIMS, plan=self.PLAN, n_max=64, ring_mib=16, arena_pages=64, **kw)
        _close(r)
        return r

    def test_legacy_vs_r1_r2_r4_byte_identical_under_cuda_graph(self) -> None:
        ref = self._run(r1=False, r2=False, r4=False)
        new = self._run(r1=True, r2=True, r4=True)
        self.assertEqual(ref["n_pages"], new["n_pages"])
        self.assertEqual(ref["digest"], new["digest"])
        self.assertTrue(new["registered"] and new["direct_ready"] and new["doorbell"])
        self.assertGreater(new["sink"]["direct_pages"], 0)
        self.assertGreater(new["r4"]["forked"], 0)
        self.assertIsNone(new["r4"]["disabled"])
        self.assertEqual(new["r4"]["hazards"], 0)
        self.assertEqual(ref["ctl_flag"], 0)
        self.assertEqual(new["ctl_flag"], 0)
        for k in ("r1", "r2", "r4"):                                # each switch alone is byte-identical too
            one = self._run(**{x: x == k for x in ("r1", "r2", "r4")})
            self.assertEqual(one["digest"], ref["digest"], k)

    def test_overflow_flag_still_raised_by_forked_taps(self) -> None:
        import torch

        from fpn_serve.capture.ring import Span

        r = run_gpu_capture(self.DIMS, r1=True, r2=True, r4=True, plan=self.PLAN[:2], n_max=64, ring_mib=16,
                            arena_pages=16)
        be, sess = r["_sess"].ring.backend, r["_sess"]
        self.assertGreater(r["r4"]["forked"], 0)
        be.begin_step(Span(sess.ring.write_wp, 0), 64 + 7)        # n_valid > capture size: fail-closed flag
        r["_graph"].replay()
        be.end_step()
        torch.cuda.current_stream().synchronize()
        self.assertEqual(int(be.ctl.cpu()[2]), 1)
        _close(r)


# ======================================================================================================= benchmark
BENCH_DIMS = ModelDims(n_layers=36, d_model=2560, n_q_heads=32, n_kv_heads=8, head_dim=128, d_ff=9728,
                       name="qwen3-4b-shaped")


def _bench(mode: str) -> dict:
    flags = dict(legacy=(0, 0, 0), r1=(1, 0, 0), r2=(0, 1, 0), r4=(0, 0, 1), all=(1, 1, 1))[mode]
    r1, r2, r4 = (bool(f) for f in flags)
    n_req, prompt, decode = 8, 128, 48
    plan = [[(f"q{i}", prompt)] for i in range(n_req)] + [[(f"q{i}", 1) for i in range(n_req)]] * decode
    res = run_gpu_capture(BENCH_DIMS, r1=r1, r2=r2, r4=r4, plan=plan, n_max=prompt, ring_mib=350,
                          page_store_mib=4096, python_work_s=0.002)
    res["graph_ms_decode8"] = graph_replay_ms(res, 8)
    res["graph_ms_prefill128"] = graph_replay_ms(res, 128, iters=50)
    _close(res)
    out = {k: v for k, v in res.items() if not k.startswith("_")}
    out["mode"] = mode
    out["row_bytes"] = CaptureLayout.build(BENCH_DIMS, CaptureOptions()).stride_bytes
    return out


if __name__ == "__main__":
    if len(sys.argv) >= 3 and sys.argv[1] == "--bench":
        print(json.dumps(_bench(sys.argv[2])), flush=True)
    else:
        unittest.main()
