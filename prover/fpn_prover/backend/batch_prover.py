# SPDX-License-Identifier: Apache-2.0
"""True vectorized cross-request Relation 2 v2 batch proving (`C4`, `B = 8-16`).

`BatchProver.prove_batch` proves B requests that share one public `FullInferenceEnvelope` (hence one
static `CircuitDesc` / `circuit_root`) in lock step: every request owns an independent `Fpn2Transcript`
and independent OS-CSPRNG blinding, and emits its own standard `8 MiB FPN2` container, while the heavy
kernels of all B requests run as ONE batched `(B, ...)` pass each (see `cuda_engine.KernelRendezvous`):

  * Phase-1 / Phase-10 / mask / PCS-blinding commitments: one batched Mobius + one `(3B, 8N)` NTT + one
    interleaved coset BLAKE2b Merkle pass per level for all B requests (`build_batched_coset_merkle_trees`);
  * masked LogUp-GKR: one batched fraction tree and one vectorized `(B, 2^k, 3)` layer round per round;
  * Libra-masked symbolic sumchecks: one vectorized (or one segmented fused `sc_multi`) round evaluation
    and fold over `(B, 3, 2^{v-r})` tables per round with per-request challenges;
  * Basefold opening: batched pair sums / halvings, `fold4_batch` over `(B, M_r)` codewords and batched
    folded-layer Merkle trees per round.

There is NO per-request serial GPU loop: the number of kernel passes is independent of B.
The encoded static descriptor (AST + `circuit_root`) is compiled ONCE in `__init__`.
"""

import mmap
import os
import pickle
import secrets
import tempfile
import time
import warnings
from pathlib import Path
from collections.abc import Iterable, Iterator

import numpy as np

from ..circuit import dsl as Z
from ..circuit import llm_v3
from ..runtime.full_trace_commit import FullInferenceEnvelope, FullInferenceStatement
from ..runtime.full_witness import FullInferenceWitness
from . import cuda_engine as CE
from . import folded_engine as FE
from . import relation2 as R2


# ---------------------------------------------------------------------------------------------- parallel compile
# The per-request circuit construction + witness fill (`llm_v3._compile_llm_v3_circuit_only`) is pure Python that
# would otherwise run B times in series under the GIL.  For a batch it runs in forked worker processes (CPU
# Poseidon2 backend, bit-identical to the GPU one) and the compiled circuits come back as cloudpickle blobs.  The
# children inherit the parent's DSL atom-intern table (the static descriptor was compiled in `__init__`), so atom
# ids agree; a child that would intern a new key, fail, or produce an oversized blob returns None and that request
# is compiled in-process exactly as before.
_FORK_JOBS: list | None = None
_MAX_BLOB = 2 << 30


def _reset_inherited_pools(workers: int = 2):
    """Thread pools are not inherited across fork(): give the child fresh, small ones (no oversubscription)."""
    from concurrent.futures import ThreadPoolExecutor
    from . import folded_vec, poseidon2
    poseidon2._POOL.clear()
    poseidon2._POOL.append(ThreadPoolExecutor(max_workers=workers))
    folded_vec._CTR_POOL = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="fpn-ctr")
    Z._AES_POOL = None


def _handoff_dir() -> Path:
    shm = Path("/dev/shm")
    return shm if shm.is_dir() and os.access(shm, os.W_OK) else Path(tempfile.gettempdir())


def _load_handoff(path: str):
    try:
        with open(path, "rb") as fh, mmap.mmap(fh.fileno(), 0, access=mmap.ACCESS_READ) as mm:
            return pickle.loads(mm)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


def _indexed_job(i):
    return i, _compile_job(i)


def _compile_job(i):
    try:
        import cloudpickle
        _reset_inherited_pools()
        env, stmt, wit, queries = _FORK_JOBS[i]
        n0 = len(Z._KID)
        out = llm_v3._compile_llm_v3_circuit_only(env, stmt, wit, engine=None)
        if len(Z._KID) != n0:
            return None
        pre = _precompute_phase1(out[0], queries)
        # Large compact arrays travel as raw .npy files (memory-mapped by the parent and uploaded straight to the
        # device), so the parent's GIL-bound unpickle only rebuilds the circuit object graph.
        base = _handoff_dir()
        for j, (key, arrs) in enumerate(list(pre.items())):
            spilled = []
            for k, arr in enumerate(arrs):
                if arr is None or arr.nbytes < (1 << 20) or k == 0:
                    spilled.append(arr)
                    continue
                fpath = base / f"fpn-c4-{os.getppid()}-{i}-{j}-{k}-{secrets.token_hex(4)}.npy"
                np.save(fpath, arr)
                spilled.append(("npy", str(fpath)))
            pre[key] = tuple(spilled)
        # Hand the compiled request over through a private RAM-backed file (deleted by the parent right after it
        # is loaded): pushing ~0.5-1 GB pickles through the pool's single result pipe serializes the batch.
        path = _handoff_dir() / f"fpn-c4-{os.getppid()}-{i}-{secrets.token_hex(6)}.pkl"
        fd = os.open(path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
        with os.fdopen(fd, "wb") as fh:
            cloudpickle.dump((out, pre), fh, protocol=5)
        if path.stat().st_size > _MAX_BLOB:
            path.unlink()
            return None
        return str(path)
    except Exception:  # noqa: BLE001  (fall back to the in-process compile, which raises the real error)
        return None


def _precompute_phase1(cir, queries):
    """Phase-1 work that depends on the witness only (no Fiat-Shamir challenge): LogUp multiplicities and the
    compact device-assembly inputs of every large phase-1 PCS group, packed exactly as `prove_relation2_multiphase`
    packs them (same deterministic structural planner)."""
    from . import folded_engine as FE
    for name in sorted(cir.lookups):
        lk = cir.lookups[name]
        Z._logup_mult(cir, lk, rng=None)
        lk._fpn_mult_done = True
    p1 = [v for v in cir.vecs if v.phase == 1]
    p10 = [v for v in cir.vecs if v.phase == 10]
    n_group = FE.choose_group_nbits(p1 + p10, queries=queries, min_n=10)
    lists, _pl, ns = FE.pack_phase_adaptive(p1, n_group, queries, start_group_idx=0)
    return {FE.group_key(items): FE.group_compact_host(items, ng, queries)
            for items, ng in zip(lists, ns) if ng >= FE.DEV_GROUP_MIN_N}


def _compile_in_children(env, chunk, workers, queries):
    import multiprocessing as mp
    global _FORK_JOBS
    _FORK_JOBS = [(env, s, w, queries) for s, w in chunk]
    import gc
    gc.collect()
    gc.freeze()          # children never finalize inherited (device-backed) objects
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", DeprecationWarning)    # fork of a process with idle helper threads
            ctx = mp.get_context("fork")
            out = [None] * len(chunk)
            with ctx.Pool(processes=max(1, min(workers, len(chunk)))) as pool:
                # Load each compiled request in the parent as soon as its worker finishes, overlapping the parent's
                # (GIL-bound) unpickling with the workers still compiling.
                for i, path in pool.imap_unordered(_indexed_job, range(len(chunk))):
                    out[i] = _load_handoff(path) if path is not None else None
            return out
    except Exception:  # noqa: BLE001
        for left in _handoff_dir().glob(f"fpn-c4-{os.getpid()}-*"):
            left.unlink(missing_ok=True)
        return [None] * len(chunk)
    finally:
        gc.unfreeze()
        _FORK_JOBS = None


class BatchProver:
    """Prove same-envelope requests as true lock-step `(B, ...)` batches."""

    def __init__(self, env: FullInferenceEnvelope, *, engine=None, queries=128, gkr_masks=8,
                 profile=None, max_batch: int = 16, compile_workers: int = 16):
        if max_batch < 1:
            raise ValueError("max_batch must be >= 1")
        self._env = env
        self._engine = engine if engine is not None else CE.default_engine()
        self._queries = queries
        self._gkr_masks = gkr_masks
        self._profile = dict(R2.LLM_STD_V1 if profile is None else profile)
        self.max_batch = int(max_batch)
        self.compile_workers = int(compile_workers)
        R2.ensure_threadsafe_dsl_interning()   # circuits of a batch are built concurrently in lock-step threads
        # Static circuit setup happens exactly once per prover (shared read-only by every batch): the ONE unified
        # circuit's descriptor is compiled from the public envelope alone (the same compile zero-trust clients run).
        desc, root = llm_v3.compile_llm_v3_descriptor_and_root(
            env, queries=queries, gkr_masks=gkr_masks, profile=self._profile,
        )
        self._set_descriptor(desc, root)
        self.last_stats: dict = {}
        self.last_compile_stats: dict = {}

    def _set_descriptor(self, desc, root):
        self.expected_desc, self.expected_circuit_root = desc, root
        self._descriptor = R2._StaticDescriptor(layout=None, encoded=None if desc is None else (desc, root))

    def _ensure_descriptor(self, stmt, witness):
        if self.expected_desc is not None:
            return
        old = Z.FORCE
        Z.FORCE = True
        try:
            art = llm_v3.compile_and_prove_llm_v3(self._env, stmt, witness, queries=self._queries,
                                                  gkr_masks=self._gkr_masks, profile=self._profile, _desc_only=True)
        finally:
            Z.FORCE = old
        self._set_descriptor(art.desc, art.circuit_root)

    @property
    def engine(self):
        return self._engine

    def _prove_one(self, stmt, witness, blob=None):
        token = R2._static_descriptor.set(self._descriptor)
        try:
            if blob is None:
                return llm_v3.compile_and_prove_llm_v3(
                    self._env, stmt, witness, engine=self._engine,
                    queries=self._queries, gkr_masks=self._gkr_masks, profile=self._profile,
                )
            compiled, pre = blob
            del blob
            tok_pre = FE.PRECOMPACT.set(pre)
            try:
                return llm_v3.prove_compiled_llm_v3(
                    compiled, stmt, engine=self._engine,
                    queries=self._queries, gkr_masks=self._gkr_masks, profile=self._profile,
                )
            finally:
                FE.PRECOMPACT.reset(tok_pre)
                for arrs in pre.values():                 # unconsumed spilled arrays (never expected)
                    for a in arrs:
                        if isinstance(a, tuple) and a and a[0] == "npy":
                            try:
                                os.unlink(a[1])
                            except OSError:
                                pass
        finally:
            R2._static_descriptor.reset(token)

    def prove_batch(self, requests: Iterable[tuple[FullInferenceStatement, FullInferenceWitness]]
                    ) -> list[R2.Relation2Artifacts]:
        """Prove up to `max_batch` requests per lock-step batch; returns one artifact per request (in order)."""
        reqs = list(requests)
        out: list[R2.Relation2Artifacts] = []
        stats: dict = {}
        cstats = {"parallel_compile_s": 0.0, "parallel_compiled": 0, "requests": 0}
        for start in range(0, len(reqs), self.max_batch):
            chunk = reqs[start:start + self.max_batch]
            self._ensure_descriptor(*chunk[0])
            blobs = [None] * len(chunk)
            t0 = time.perf_counter()
            if len(chunk) > 1 and self.compile_workers > 0:
                blobs = _compile_in_children(self._env, chunk, self.compile_workers, self._queries)
            cstats["parallel_compile_s"] += time.perf_counter() - t0
            cstats["parallel_compiled"] += sum(b is not None for b in blobs)
            cstats["requests"] += len(chunk)

            def take(i, holder=blobs):
                b, holder[i] = holder[i], None       # hand the blob over (and drop our reference)
                return b

            if len(chunk) == 1:
                # A width-1 "batch" is the solo prover: no rendezvous, so the solo VRAM policy applies (resident
                # Basefold codewords are reclaimed before the GKR tree build and pool blocks are returned between
                # heavy passes).  Under a width-1 rendezvous those reclaims are disabled and the unified P256 circuit
                # does not fit an 84 GB card (OOM, or minutes of allocator thrash next to a co-resident vLLM).
                out.append(self._prove_one(*chunk[0], take(0)))
                continue
            fns = [(lambda s=s, w=w, i=i: self._prove_one(s, w, take(i))) for i, (s, w) in enumerate(chunk)]
            arts, rdv = CE.run_lockstep_batch(self._engine, fns)
            out.extend(arts)
            for op, st in rdv.stats().items():
                acc = stats.setdefault(op, {"calls": 0, "launches": 0, "max_width": 0, "wall_s": 0.0})
                acc["calls"] += st["calls"]
                acc["launches"] += st["launches"]
                acc["max_width"] = max(acc["max_width"], st["max_width"])
                acc["wall_s"] = round(acc["wall_s"] + float(st.get("wall_s", 0.0)), 4)
        self.last_stats = stats
        self.last_compile_stats = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in cstats.items()}
        return out

    def prove(self, requests: Iterable[tuple[FullInferenceStatement, FullInferenceWitness]]
              ) -> Iterator[R2.Relation2Artifacts]:
        """Streaming wrapper: consumes `requests` in lock-step chunks of `max_batch`."""
        chunk = []
        for item in requests:
            chunk.append(item)
            if len(chunk) == self.max_batch:
                yield from self.prove_batch(chunk)
                chunk = []
        if chunk:
            yield from self.prove_batch(chunk)

    def prove_sequential_baseline(self, requests) -> list[R2.Relation2Artifacts]:
        """Reference B = 1 x B serial baseline (benchmark comparison only; never used for serving)."""
        return [self._prove_one(s, w) for s, w in requests]
