# SPDX-License-Identifier: Apache-2.0
"""C4 multi-lane batch proving: L lock-step `BatchProver` lanes in separate processes sharing one GPU.

A single lock-step batch alternates host phases (per-request Python: Fiat-Shamir, witness fills, structure walks,
all GIL-serialized) and batched GPU passes, so the GPU idles during host phases and vice versa.  A lane pool splits
one batch of B requests into L lanes of ~B/L requests; each lane is a persistent spawned process that runs the
unchanged lock-step `BatchProver` (every GPU pass still covers all requests of its lane in one `(W, ...)` launch),
and the lanes' host phases overlap each other's GPU passes.  Lanes attach to a private CUDA MPS server (when the
MPS control binary is available) so their kernels share the device without context time-slicing; each lane's CuPy
pool is capped to its VRAM share and the `ResourceBudget`-driven partitions honour that cap.

Every request keeps its own transcript, randomness and container; proofs are byte-for-byte the standard format.
"""
from __future__ import annotations

import multiprocessing as mp
import shutil
import subprocess
import time
from pathlib import Path

from ..runtime.budget import child_process_env, scoped_process_env

_LANE_ENV_KEYS = ("CUDA_MPS_PIPE_DIRECTORY", "CUDA_MPS_LOG_DIRECTORY")


class MpsServer:
    """Private CUDA MPS control daemon (own pipe directory: processes without that env are unaffected)."""

    def __init__(self, root: Path):
        self.root = Path(root)
        self.pipe = self.root / "pipe"
        self.log = self.root / "log"
        self.ok = False

    def env(self) -> dict:
        return {"CUDA_MPS_PIPE_DIRECTORY": str(self.pipe), "CUDA_MPS_LOG_DIRECTORY": str(self.log)}

    def start(self) -> bool:
        exe = shutil.which("nvidia-cuda-mps-control")
        if exe is None:
            return False
        self.pipe.mkdir(parents=True, exist_ok=True)
        self.log.mkdir(parents=True, exist_ok=True)
        env = child_process_env(self.env())
        r = subprocess.run([exe, "-d"], env=env, capture_output=True, text=True, timeout=30)
        self.ok = r.returncode == 0
        return self.ok

    def stop(self):
        if not self.ok:
            return
        exe = shutil.which("nvidia-cuda-mps-control")
        env = child_process_env(self.env())
        try:
            subprocess.run([exe], input="quit\n", env=env, capture_output=True, text=True, timeout=60)
        finally:
            self.ok = False


def _lane_main(conn, env, queries, gkr_masks, profile, width, vram_fraction, compile_workers, async_pool):
    import cupy as cp
    if async_pool:
        # Stream-ordered driver pool: freed memory is returned to the device (no cross-lane fragmentation); the
        # prover's budgets then follow live device-wide free memory (`memGetInfo`), shared by all lanes.
        cp.cuda.set_allocator(cp.cuda.MemoryAsyncPool().malloc)
    elif vram_fraction:
        cp.get_default_memory_pool().set_limit(fraction=float(vram_fraction))
    from . import batch_prover as BP
    from . import cuda_engine as CE
    eng = CE.CudaEngine()
    bp = BP.BatchProver(env, engine=eng, queries=queries, gkr_masks=gkr_masks, profile=profile,
                        max_batch=width, compile_workers=compile_workers)
    conn.send(("ready", bp.expected_desc, bp.expected_circuit_root))
    while True:
        msg = conn.recv()
        if msg is None:
            break
        try:
            t0 = time.perf_counter()
            arts = bp.prove_batch(msg)
            conn.send(("ok", arts, {"wall_s": time.perf_counter() - t0, "kernel_stats": bp.last_stats,
                                    "compile_stats": bp.last_compile_stats}))
        except BaseException as exc:  # noqa: BLE001
            conn.send(("err", f"{type(exc).__name__}: {exc}", None))
        finally:
            cp.get_default_memory_pool().free_all_blocks()
            cp.cuda.Device().synchronize()
    conn.close()


class LanePool:
    """Persistent pool of `lanes` lock-step prover processes for one envelope."""

    def __init__(self, env, *, lanes: int, lane_width: int, queries=128, gkr_masks=8, profile=None,
                 vram_fraction: float | None = None, compile_workers: int = 4, mps_root: str | None = None,
                 async_pool: bool = True):
        self.lanes = int(lanes)
        self.lane_width = int(lane_width)
        self.mps = None
        if mps_root:
            m = MpsServer(Path(mps_root))
            if m.start():
                self.mps = m
        frac = vram_fraction if vram_fraction is not None else round(0.94 / self.lanes, 3)
        ctx = mp.get_context("spawn")
        self.procs, self.conns = [], []
        with scoped_process_env(_LANE_ENV_KEYS, self.mps.env() if self.mps is not None else None):
            for _ in range(self.lanes):
                parent, child = ctx.Pipe()
                p = ctx.Process(target=_lane_main, args=(child, env, queries, gkr_masks, profile, self.lane_width,
                                                         frac, compile_workers, async_pool), daemon=False)
                p.start()
                self.procs.append(p)
                self.conns.append(parent)
        ready = [c.recv() for c in self.conns]
        roots = {(r[1], r[2]) for r in ready}
        if len(roots) != 1:
            raise RuntimeError("lanes compiled different static descriptors")
        self.expected_desc, self.expected_circuit_root = next(iter(roots))
        self.last_lane_stats: list = []

    def prove_batch(self, reqs):
        reqs = list(reqs)
        n = len(reqs)
        per = -(-n // self.lanes)
        chunks = [reqs[i:i + per] for i in range(0, n, per)]
        for c, chunk in zip(self.conns, chunks):
            c.send(chunk)
        out, stats = [], []
        for c, _chunk in zip(self.conns, chunks):
            kind, arts, st = c.recv()
            if kind != "ok":
                raise RuntimeError(f"lane failed: {arts}")
            out.extend(arts)
            stats.append(st)
        self.last_lane_stats = stats
        return out

    def close(self):
        for c in self.conns:
            try:
                c.send(None)
            except Exception:  # noqa: BLE001
                pass
        for p in self.procs:
            p.join(timeout=60)
            if p.is_alive():
                p.terminate()
        if self.mps is not None:
            self.mps.stop()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()
        return False
