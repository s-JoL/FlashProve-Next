# SPDX-License-Identifier: Apache-2.0
"""Portable engine for the relation-3 prover kernels in `kernels/goldilocks_ntt.cu`.

Two interchangeable executors expose the same primitive operations on NumPy uint64 arrays:

  * `CudaEngine`   -- CuPy `RawModule` (NVRTC) on an NVIDIA GPU (RTX 4070 Ti SUPER, H100, ...);
  * `HostEngine`   -- the same .cu compiled for the CPU through `kernels/host_emulation.cpp`
                      (sequential thread emulation) so parity can be checked without CUDA.

`commit_pipeline` / `fold_chain` / `gkr_tree` build the folded-PCS commitment, the fused coset-4
fold chain with Merkle roots and the FracLogUp fraction tree from those primitives; their results
are bit-exact with `folded_pcs.zk_commit` / `zk_open` and `frac_logup_gkr.build_tree`.
Layouts: an Fp3 vector is a (n, 3) uint64 array (limb 0 = constant term); a codeword of length L is
stored in natural order (position j = evaluation at w^j).
"""
import gc
import os
import shutil
import subprocess
import tempfile
import time
import time

import numpy as np

P = (1 << 64) - (1 << 32) + 1
HERE = os.path.dirname(os.path.abspath(__file__))
KERNEL = os.path.join(HERE, "kernels", "goldilocks_ntt.cu")
HOST = os.path.join(HERE, "kernels", "host_emulation.cpp")
RATE = 8
FRAC_TILE = 128       # pairs per block of the tiled fraction_layer kernel (== FRAC_TILE in the .cu)


def root_of_unity(length):
    return pow(7, (P - 1) // length, P)


def stage_twiddles(n):
    out, half = [], 1
    while half < n:
        w = pow(7, (P - 1) // (2 * half), P)
        cur = 1
        for _ in range(half):
            out.append(cur)
            cur = cur * w % P
        half <<= 1
    return np.array(out, dtype=np.uint64)


# ---------------------------------------------------------------------------- Bailey SMEM NTT pass plan
TILE_LOG_MAX = 12      # <= 2^12-point shared-memory butterflies per tile (32 KiB of Words)
SMEM_LOG = 12          # tile words per block (2^m << c) <= 2^12 -> <= 32 KiB + 3 KiB factors < 48 KiB
COLS_LOG_MAX = 5       # <= 32 consecutive tiles per block (256-byte coalesced segments)


def bailey_plan(log_n, max_tile_log=TILE_LOG_MAX, smem_log=SMEM_LOG, max_cols_log=COLS_LOG_MAX):
    """Pass plan [(s, m, c), ...] of `bailey_pass` for a length-2^log_n NTT (shared by both engines).

    The log_n radix-2 stages are split into ceil(log_n / max_tile_log) balanced groups of m stages
    (e.g. 2^27 -> 9 + 9 + 9, 2^24 -> 12 + 12, 2^13 -> 7 + 6); pass (s, m, c) runs stages s .. s+m-1 on
    2^m-point shared-memory tiles, 2^c tiles per block.  The first pass also does the bit reversal.
    """
    if type(log_n) is not int or not 1 <= log_n <= 32:
        raise ValueError("bailey_plan needs 1 <= log_n <= 32")
    if not 1 <= max_tile_log <= TILE_LOG_MAX or not max_tile_log <= smem_log <= SMEM_LOG:
        raise ValueError("invalid tile / shared-memory limits")
    passes = -(-log_n // max_tile_log)
    sizes = [log_n // passes + (1 if i < log_n % passes else 0) for i in range(passes)]
    plan, s = [], 0
    for m in sizes:
        c = max(0, min(s, smem_log - m, max_cols_log))
        plan.append((s, m, c))
        s += m
    return plan


def check_plan(log_n, plan):
    """A plan must run every stage exactly once, in order, within the shared-memory budget."""
    s = 0
    for p in plan:
        if len(p) != 3 or any(type(v) is not int for v in p):
            raise ValueError("malformed Bailey pass")
        ps, m, c = p
        if ps != s or not 1 <= m <= TILE_LOG_MAX or not 0 <= c <= ps or m + c > SMEM_LOG + COLS_LOG_MAX \
                or (1 << m) << c > 1 << SMEM_LOG:
            raise ValueError(f"invalid Bailey pass {p}")
        s += m
    if s != log_n:
        raise ValueError("Bailey plan does not cover every stage")
    return [tuple(p) for p in plan]


def bailey_smem_bytes(m, c):
    return 8 * (((1 << m) << c) + (m << c))


LOCAL_TWIDDLES = None


def local_twiddles():
    """Stage-packed twiddles of length 2^12 (4095 words): serves every pass with m <= 12."""
    global LOCAL_TWIDDLES
    if LOCAL_TWIDDLES is None:
        LOCAL_TWIDDLES = stage_twiddles(1 << TILE_LOG_MAX)
    return LOCAL_TWIDDLES


def to_array(values):
    """List of Fp3 tuples -> (n, 3) uint64."""
    return np.array(values, dtype=np.uint64).reshape(-1, 3)


def to_tuples(arr):
    return [tuple(int(x) for x in row) for row in np.asarray(arr).reshape(-1, 3)]


# ============================================================================ executors
class HostEngine:
    """Runs the CUDA kernels on the CPU via the host-emulation harness (parity testing)."""

    name = "host-emulation"

    def __init__(self, workdir=None, compiler=None):
        compiler = compiler or shutil.which("c++") or shutil.which("clang++") or shutil.which("g++")
        if not compiler:
            raise RuntimeError("no C++ compiler for the host emulation")
        self.dir = workdir or tempfile.mkdtemp(prefix="fpn-host-emu-")
        self.exe = os.path.join(self.dir, "host_emulation")
        subprocess.run([compiler, "-std=c++17", "-O2", "-o", self.exe, HOST], check=True,
                       capture_output=True)

    def _run(self, op, words):
        # Stream each buffer directly to the helper's stdin without concatenating multi-GB copies.
        with subprocess.Popen(
            [self.exe, op], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE
        ) as proc:
            assert proc.stdin is not None and proc.stdout is not None and proc.stderr is not None
            try:
                for w in words:
                    arr = np.ascontiguousarray(w, dtype="<u8")
                    mv = memoryview(arr).cast("B")
                    step = 16 << 20
                    for off in range(0, len(mv), step):
                        proc.stdin.write(mv[off:off + step])
                proc.stdin.close()
            except BrokenPipeError:
                pass
            out = proc.stdout.read()
            err = proc.stderr.read()
            rc = proc.wait()
            if rc != 0:
                raise subprocess.CalledProcessError(rc, [self.exe, op], output=out, stderr=err)
            return out

    def fold4(self, code, inv_omega, inv_iota, ra, rb):
        quarter = len(code) // 4
        chunk = 1 << 18
        if quarter <= chunk:
            out = self._run("fold4", [[quarter, inv_omega, inv_iota, 1], list(ra) + list(rb), code])
            return np.frombuffer(out, dtype="<u8").reshape(quarter, 3).astype(np.uint64)
        res = np.empty((quarter, 3), dtype=np.uint64)
        base_pow = 1
        step_pow = pow(int(inv_omega), chunk, P)
        for j in range(0, quarter, chunk):
            end = min(j + chunk, quarter)
            c = end - j
            parts = [code[k * quarter + j:k * quarter + end] for k in range(4)]
            out = self._run("fold4", [[c, inv_omega, inv_iota, base_pow], list(ra) + list(rb), *parts])
            res[j:end] = np.frombuffer(out, dtype="<u8").reshape(c, 3)
            base_pow = (base_pow * step_pow) % P
        return res

    def merkle_leaves(self, code):
        quarter = len(code) // 4
        chunk = 1 << 18
        if quarter <= chunk:
            out = self._run("leaf", [[quarter], code])
            return np.frombuffer(out, dtype=np.uint8).reshape(quarter, 32).copy()
        res = np.empty((quarter, 32), dtype=np.uint8)
        for j in range(0, quarter, chunk):
            end = min(j + chunk, quarter)
            c = end - j
            parts = [code[k * quarter + j:k * quarter + end] for k in range(4)]
            out = self._run("leaf", [[c], *parts])
            res[j:end] = np.frombuffer(out, dtype=np.uint8).reshape(c, 32)
        return res

    def merkle_layer(self, nodes):
        count = len(nodes) // 2
        chunk = 1 << 18
        if count <= chunk:
            words = np.ascontiguousarray(nodes).view("<u8")
            out = self._run("layer", [[count], words])
            return np.frombuffer(out, dtype=np.uint8).reshape(count, 32).copy()
        res = np.empty((count, 32), dtype=np.uint8)
        for i in range(0, count, chunk):
            end = min(i + chunk, count)
            words = np.ascontiguousarray(nodes[2 * i:2 * end]).view("<u8")
            out = self._run("layer", [[end - i], words])
            res[i:end] = np.frombuffer(out, dtype=np.uint8).reshape(end - i, 32)
        return res

    def ntt_rows(self, rows, plan=None):
        """Natural-order NTT of each row via the generalized Bailey SMEM passes (`bailey_pass`)."""
        rows = np.atleast_2d(np.asarray(rows, dtype=np.uint64))
        n = rows.shape[1]
        if n < 2 or n & (n - 1):
            raise ValueError("NTT length must be a power of two >= 2")
        plan = check_plan(n.bit_length() - 1, plan or bailey_plan(n.bit_length() - 1))
        flat_plan = [w for p in plan for w in p]
        tw = local_twiddles()
        if rows.shape[0] > 1 and n >= (1 << 20):
            res = np.empty_like(rows)
            for ri in range(rows.shape[0]):
                out = self._run("bailey", [[n.bit_length() - 1, 1, len(plan)], flat_plan, rows[ri:ri + 1], tw])
                res[ri] = np.frombuffer(out, dtype="<u8")
            return res
        out = self._run("bailey", [[n.bit_length() - 1, rows.shape[0], len(plan)], flat_plan, rows, tw])
        return np.frombuffer(out, dtype="<u8").reshape(rows.shape).astype(np.uint64)

    def ntt_rows_radix2(self, rows):
        """Legacy reference path: ntt_bitrev + log2(n) global ntt_stage launches."""
        rows = np.atleast_2d(rows)
        n = rows.shape[1]
        out = self._run("ntt", [[n.bit_length() - 1, rows.shape[0]], rows, stage_twiddles(n)])
        return np.frombuffer(out, dtype="<u8").reshape(rows.shape).astype(np.uint64)

    def ntt8192(self, message):
        out = self._run("ntt8192", [[len(message)], message, stage_twiddles(8192)])
        return np.frombuffer(out, dtype="<u8").astype(np.uint64)

    def mobius(self, cells):
        out = self._run("mobius", [[len(cells)], cells])
        return np.frombuffer(out, dtype="<u8").reshape(-1, 3).astype(np.uint64)

    def fraction_layer(self, nodes):
        """nodes: (2 pairs, 6) = (num, den) Fp3 pairs -> (pairs, 6)."""
        pairs = len(nodes) // 2
        out = self._run("frac", [[pairs], nodes])
        return np.frombuffer(out, dtype="<u8").reshape(pairs, 6).astype(np.uint64)

    def basefold_round(self, f, w, r):
        n = len(f)
        chunk = 1 << 20
        if n <= chunk:
            out = np.frombuffer(self._run("sumcheck", [[n], list(r), f, w]), dtype="<u8").astype(np.uint64)
            return out[:9].reshape(3, 3), out[9:].reshape(n // 2, 3)
        acc = np.zeros((3, 3), dtype=np.uint64)
        halved = np.empty((n // 2, 3), dtype=np.uint64)
        for i in range(0, n, chunk):
            end = min(i + chunk, n)
            out = np.frombuffer(self._run("sumcheck", [[end - i], list(r), f[i:end], w[i:end]]), dtype="<u8")
            t = out[:9].reshape(3, 3)
            for row in range(3):
                for limb in range(3):
                    acc[row, limb] = (int(acc[row, limb]) + int(t[row, limb])) % P
            halved[i // 2:end // 2] = out[9:].reshape((end - i) // 2, 3)
        return acc, halved

    def halve(self, f, r):
        n = len(f)
        chunk = 1 << 20
        if n <= chunk:
            out = np.frombuffer(self._run("halve", [[n], list(r), f]), dtype="<u8").astype(np.uint64)
            return out.reshape(n // 2, 3)
        res = np.empty((n // 2, 3), dtype=np.uint64)
        for i in range(0, n, chunk):
            end = min(i + chunk, n)
            out = np.frombuffer(self._run("halve", [[end - i], list(r), f[i:end]]), dtype="<u8")
            res[i // 2:end // 2] = out.reshape((end - i) // 2, 3)
        return res

    @staticmethod
    def dev(a):
        return np.asarray(a)

    @staticmethod
    def host(a):
        return np.asarray(a)

    @staticmethod
    def fadd(a, b):
        from .field import CPU
        return CPU.add(a, b)

    @staticmethod
    def fsub(a, b):
        from .field import CPU
        return CPU.sub(a, b)

    def sync(self):
        pass


class CudaEngine:
    """CuPy/NVRTC executor (`--std=c++17`); arrays stay on the device between kernels."""

    name = "cuda"

    def __init__(self, block=256):
        import cupy as cp  # noqa: PLC0415  (GPU-only dependency)
        self.cp = cp
        self.device_id = int(cp.cuda.runtime.getDevice())
        with open(KERNEL) as f:
            src = f.read()
        # Reuse the scalar fold arithmetic with one CUDA grid row per request.
        fold_start = src.index('extern "C" __global__ void fold4_fp3(')
        fold_end = src.index("\n}", fold_start) + 2
        batch_fold = src[fold_start:fold_end].replace("void fold4_fp3(", "void fold4_batch_fp3(", 1)
        batch_fold = batch_fold.replace(
            "    if (j >= quarter) return;",
            "    if (j >= quarter) return;\n"
            "    size_t batch = blockIdx.y;\n"
            "    input += batch * 4 * quarter;\n"
            "    output += batch * quarter;\n"
            "    challenges += batch * 6;",
        )
        src += "\n" + batch_fold + "\n"
        self.mod = cp.RawModule(code=src, options=("--std=c++17",))
        self.k = {name: self.mod.get_function(name) for name in (
            "ntt_bitrev", "ntt_stage", "mobius_stage", "fold4_fp3", "fold4_batch_fp3", "merkle_leaf_blake2b",
            "merkle_layer_blake2b", "fraction_layer", "basefold_round_terms", "fp3_pair_sum", "halve_fp3",
            "ntt8192", "bailey_pass", "gkr_round_terms", "mobius_pass", "lde_coset_rows", "lde_interleave",
            "merkle_leaf_blake2b_batch", "assemble_group_cells")}
        self.block = block
        self._tw = {}
        pp = "0xFFFFFFFF00000001ULL"
        self._fadd = cp.ElementwiseKernel(
            "uint64 a, uint64 b", "uint64 c",
            f"unsigned long long r = a + b; c = (r < a || r >= {pp}) ? r - {pp} : r;", "fpn_gl_add")
        self._fsub = cp.ElementwiseKernel(
            "uint64 a, uint64 b", "uint64 c", f"c = a >= b ? a - b : a + ({pp} - b);", "fpn_gl_sub")

    def fadd(self, a, b):
        """Element-wise Goldilocks a + b on the device (same values as `CPU.add`)."""
        return self._fadd(self.dev(a), self.dev(b))

    def fsub(self, a, b):
        return self._fsub(self.dev(a), self.dev(b))

    def _grid(self, n, rows=1):
        return ((n + self.block - 1) // self.block, rows), (self.block,)

    def dev(self, a):
        return self.cp.asarray(a)

    def host(self, a):
        return self.cp.asnumpy(a)

    def twiddles(self, n):
        if n not in self._tw:
            self._tw[n] = self.cp.asarray(stage_twiddles(n))
        return self._tw[n]

    def local_twiddles(self):
        if "local" not in self._tw:
            self._tw["local"] = self.cp.asarray(local_twiddles())
        return self._tw["local"]

    def ntt_rows(self, rows, plan=None):
        """Generalized Bailey SMEM NTT: ceil(log2 n / 12) shared-memory passes (3 at n = 2^27)."""
        cp = self.cp
        rows = cp.ascontiguousarray(cp.atleast_2d(self.dev(rows)))
        r, n = rows.shape
        if n < 2 or n & (n - 1):
            raise ValueError("NTT length must be a power of two >= 2")
        log_n = n.bit_length() - 1
        out = cp.empty_like(rows)
        tw = self.local_twiddles()
        kernel = self.k["bailey_pass"]
        for i, (s, m, c) in enumerate(check_plan(log_n, plan or bailey_plan(log_n))):
            threads = min(self.block, 1 << (m + c - 1))
            kernel((n >> (m + c), r), (threads,),
                   (rows if i == 0 else out, out, tw, np.int32(log_n), np.int32(s), np.int32(m),
                    np.int32(c), np.int32(1 if i == 0 else 0)),
                   shared_mem=bailey_smem_bytes(m, c))
        return out

    def ntt_rows_bitrev_inplace(self, rows):
        """Bailey NTT of rows ALREADY in bit-reversed order, every pass in place (natural-order output)."""
        r, n = rows.shape
        log_n = n.bit_length() - 1
        tw = self.local_twiddles()
        kernel = self.k["bailey_pass"]
        for s, m, c in check_plan(log_n, bailey_plan(log_n)):
            threads = min(self.block, 1 << (m + c - 1))
            kernel((n >> (m + c), r), (threads,),
                   (rows, rows, tw, np.int32(log_n), np.int32(s), np.int32(m), np.int32(c), np.int32(0)),
                   shared_mem=bailey_smem_bytes(m, c))
        return rows

    def ntt_rows_radix2(self, rows):
        """Legacy reference path: ntt_bitrev + log2(n) global ntt_stage launches."""
        cp = self.cp
        rows = cp.ascontiguousarray(cp.atleast_2d(self.dev(rows)))
        r, n = rows.shape
        out = cp.empty_like(rows)
        g, b = self._grid(n, r)
        self.k["ntt_bitrev"](g, b, (rows, out, np.int32(n.bit_length() - 1), np.uint64(n)))
        tw = self.twiddles(n)
        g, b = self._grid(n // 2, r)
        half = 1
        while half < n:
            self.k["ntt_stage"](g, b, (out, tw, np.uint64(n), np.uint64(half)))
            half <<= 1
        return out

    def mobius(self, cells):
        data = self.cp.array(self.dev(cells))
        n = len(data)
        g, b = self._grid(n // 2)
        bit = 1
        while bit < n:
            self.k["mobius_stage"](g, b, (data, np.uint64(n), np.uint64(bit)))
            bit <<= 1
        return data

    def fold4(self, code, inv_omega, inv_iota, ra, rb):
        code = self.dev(code)
        quarter = len(code) // 4
        out = self.cp.empty((quarter, 3), dtype=np.uint64)
        ch = self.cp.asarray(np.array(list(ra) + list(rb), dtype=np.uint64))
        g, b = self._grid(quarter)
        self.k["fold4_fp3"](g, b, (code, out, ch, np.uint64(inv_omega), np.uint64(inv_iota), np.uint64(quarter)))
        return out

    def merkle_leaves(self, code):
        code = self.dev(code)
        quarter = len(code) // 4
        out = self.cp.empty((quarter, 32), dtype=np.uint8)
        g, b = self._grid(quarter)
        self.k["merkle_leaf_blake2b"](g, b, (code, out, np.uint64(quarter)))
        return out

    def merkle_layer(self, nodes):
        nodes = self.dev(nodes)
        count = len(nodes) // 2
        out = self.cp.empty((count, 32), dtype=np.uint8)
        g, b = self._grid(count)
        self.k["merkle_layer_blake2b"](g, b, (nodes, out, np.uint64(count)))
        return out

    def fraction_layer(self, nodes):
        nodes = self.dev(nodes)
        pairs = len(nodes) // 2
        out = self.cp.empty((pairs, 6), dtype=np.uint64)
        # Tiled kernel: one block per FRAC_TILE (= 128) pairs, staged through shared memory.
        g, b = ((pairs + FRAC_TILE - 1) // FRAC_TILE,), (FRAC_TILE,)
        self.k["fraction_layer"](g, b, (nodes, out, np.uint64(pairs)))
        return out

    def basefold_round(self, f, w, r):
        cp = self.cp
        f, w = self.dev(f), self.dev(w)
        pairs = len(f) // 2
        terms = cp.empty((3 * pairs, 3), dtype=np.uint64)
        g, b = self._grid(pairs)
        self.k["basefold_round_terms"](g, b, (f, w, terms, np.uint64(pairs)))
        half = pairs // 2
        while half >= 1:
            nxt = cp.empty((3 * half, 3), dtype=np.uint64)
            g, b = self._grid(3 * half)
            self.k["fp3_pair_sum"](g, b, (terms, nxt, np.uint64(half), np.uint64(3)))
            terms, half = nxt, half // 2
        out = cp.empty((pairs, 3), dtype=np.uint64)
        g, b = self._grid(pairs)
        self.k["halve_fp3"](g, b, (f, out, cp.asarray(np.array(r, dtype=np.uint64)), np.uint64(pairs)))
        return terms, out

    def gkr_round(self, cols, alpha):
        """FracLogUp-GKR layer-sumcheck round on device columns (w, nl, dl, nr, dr), each (2 pairs, 3): the four
        samples t = 0..3 as a (4, 3) host array (same values as `folded_air._gkr_round_np`)."""
        cp = self.cp
        pairs = len(cols[0]) // 2
        terms = cp.empty((4 * pairs, 3), dtype=np.uint64)
        g, b = self._grid(pairs)
        self.k["gkr_round_terms"](g, b, (*cols, cp.asarray(np.array(alpha, dtype=np.uint64)), terms,
                                         np.uint64(pairs)))
        half = pairs // 2
        while half >= 1:
            nxt = cp.empty((4 * half, 3), dtype=np.uint64)
            g, b = self._grid(4 * half)
            self.k["fp3_pair_sum"](g, b, (terms, nxt, np.uint64(half), np.uint64(4)))
            terms, half = nxt, half // 2
        return cp.asnumpy(terms).reshape(4, 3)

    def halve(self, f, r):
        f = self.dev(f)
        out = self.cp.empty((len(f) // 2, 3), dtype=np.uint64)
        g, b = self._grid(len(out))
        self.k["halve_fp3"](g, b, (f, out, self.cp.asarray(np.array(r, dtype=np.uint64)), np.uint64(len(out))))
        return out

    def ntt8192(self, message):
        cp = self.cp
        self.k["ntt8192"].max_dynamic_shared_size_bytes = 65536
        out = cp.empty(8192, dtype=np.uint64)
        self.k["ntt8192"]((1,), (256,), (self.dev(np.asarray(message, dtype=np.uint64)), out,
                                         self.twiddles(8192), np.int32(len(message))), shared_mem=65536)
        return out

    def sync(self):
        self.cp.cuda.Stream.null.synchronize()


def default_engine():
    try:
        return CudaEngine()
    except Exception:  # noqa: BLE001  (no GPU / no CuPy): fall back to the host emulation
        return HostEngine()


# ============================================================================ pipelines
def _host(engine, a):
    return engine.host(a) if hasattr(engine, "host") else np.asarray(a)


def xp_of(engine):
    """Array module of the engine's device arrays (CuPy for CudaEngine, NumPy for HostEngine)."""
    return getattr(engine, "cp", np)


def encode_codeword_dev(engine, cells):
    """Mobius transform + rate-1/8 RS encoding (three limb NTTs of length 8 * 2^n); the (L, 3) codeword stays on
    the engine's device (no host round trip)."""
    xp = xp_of(engine)
    n = len(cells).bit_length() - 1
    if hasattr(engine, "cp") and "lde_coset_rows" in getattr(engine, "k", ()) and n >= LDE_MIN_LOG:
        arr = engine.dev(cells).reshape(1, -1, 3)
        return _encode_lde_cuda(engine, arr)[0]
    coeffs = engine.mobius(cells)
    if n >= 24 and hasattr(xp, "cuda"):
        L = RATE << n
        out = xp.empty((L, 3), dtype=np.uint64)
        row_1 = xp.zeros((1, L), dtype=np.uint64)
        for l_idx in range(3):
            if l_idx > 0:
                row_1[0, len(coeffs):] = 0
            row_1[0, :len(coeffs)] = coeffs[:, l_idx]
            ntt_1 = engine.ntt_rows(row_1)
            out[:, l_idx] = ntt_1[0]
            del ntt_1
        del row_1, coeffs
        if L >= (1 << 27) and hasattr(engine, "_tw"):
            engine._tw.pop(L, None)
        return out
    rows = xp.zeros((3, RATE << n), dtype=np.uint64)
    rows[:, :len(coeffs)] = coeffs.T
    del coeffs
    ntt = engine.ntt_rows(rows)
    del rows
    out = xp.ascontiguousarray(ntt.T)
    del ntt
    return out


def encode_codeword(engine, cells):
    return np.ascontiguousarray(_host(engine, encode_codeword_dev(engine, cells)))


def merkle_levels_dev(engine, code):
    """Merkle levels of a codeword, kept on the engine's device (leaves first, root last)."""
    level = engine.merkle_leaves(code)
    levels = [level]
    while len(level) > 1:
        level = engine.merkle_layer(level)
        levels.append(level)
    return levels


def merkle_root(engine, code):
    return [_host(engine, lv) for lv in merkle_levels_dev(engine, code)]


def commit_pipeline_dev(engine, cells):
    """(device codeword (L, 3), device Merkle levels). Accepts either host or device (N, 3) uint64.

    Inside a lock-step `run_lockstep_batch`, the encode + Merkle build of all B requests runs as ONE
    batched (3B, 8N) NTT and ONE batched coset Merkle pass per level."""
    xp = xp_of(engine)
    rdv = active_rendezvous()
    if rdv is not None:
        return rdv.call("commit", ("commit", len(cells)), cells)
    if isinstance(cells, np.ndarray) or not hasattr(cells, "__cuda_array_interface__"):
        arr = np.asarray(cells, dtype=np.uint64).reshape(-1, 3)
    else:
        arr = xp.ascontiguousarray(cells, dtype=xp.uint64).reshape(-1, 3)
    code = encode_codeword_dev(engine, arr)
    return code, merkle_levels_dev(engine, code)


def commit_root_only_dev(engine, cells) -> bytes:
    """Compute the rate-1/8 RS codeword + coset-4 Merkle root and immediately release codeword/tree memory."""
    rdv = active_rendezvous()
    if rdv is not None:
        return rdv.call("commit_root", ("commit_root", len(cells)), cells)
    code, levels = commit_pipeline_dev(engine, cells)
    root = bytes(np.asarray(_host(engine, levels[-1][0]), dtype=np.uint8).tobytes())
    del code, levels
    return root


def commit_open_queries_dev(engine, cells, positions):
    """Re-commit `(N, 3)` cells, extract Merkle query openings at `positions`, and immediately free codeword/tree."""
    rdv = active_rendezvous()
    if rdv is not None:
        return rdv.call("commit_open", ("commit_open", len(cells), len(positions)), (cells, tuple(int(p) for p in positions)))
    code, levels = commit_pipeline_dev(engine, cells)
    root = bytes(np.asarray(_host(engine, levels[-1][0]), dtype=np.uint8).tobytes())
    vals, sibs = open_rows(engine, code, levels, positions)
    del code, levels
    depth = len(sibs)
    paths = [[bytes(sibs[d][q].tobytes()) for d in range(depth)] for q in range(len(positions))]
    return root, vals, paths


def commit_pipeline(engine, cells):
    """Returns (codeword (L, 3), Merkle levels); root = bytes(levels[-1][0])."""
    code, levels = commit_pipeline_dev(engine, cells)
    return np.ascontiguousarray(_host(engine, code)), [_host(engine, lv) for lv in levels]


def open_rows(engine, code, levels, positions):
    """Batched query openings of a committed codeword on the device: for each position p the 4 coset values
    code[p + k L/4] (k < 4, as (Q, 4, 3) host array) and the Merkle siblings levels[d][(p >> d) ^ 1] (a list over
    d of (Q, 32) host arrays) -- one gather + one device->host copy per level instead of one per value."""
    xp = xp_of(engine)
    pos = np.asarray(positions, dtype=np.int64)
    quarter = len(code) // 4
    idx = (pos[:, None] + np.arange(4, dtype=np.int64)[None, :] * quarter).reshape(-1)
    vals = np.asarray(_host(engine, code[xp.asarray(idx)])).reshape(len(pos), 4, 3)
    sibs = [np.asarray(_host(engine, levels[d][xp.asarray((pos >> d) ^ 1)])) for d in range(len(levels) - 1)]
    return vals, sibs


def fold_chain_dev(engine, code, n, challenges):
    """Device-resident fused coset-4 fold chain (zero intermediate host copies).

    Returns (layers_dev, trees_dev, roots_bytes) where layers_dev[t] is the folded codeword at layer t+1
    (t = 0 .. n//2 - 1), trees_dev[t] is the device Merkle levels for t < n//2 - 1, and roots_bytes[t] is
    the 32-byte Merkle root."""
    omega = root_of_unity(RATE << n)
    inv_iota = pow(root_of_unity(4), P - 2, P)
    layers, trees, roots, cur = [], [], [], code
    for t in range(n // 2):
        omega_t = pow(omega, 4 ** t, P)
        cur = engine.fold4(cur, pow(omega_t, P - 2, P), inv_iota, challenges[2 * t], challenges[2 * t + 1])
        layers.append(cur)
        if t < n // 2 - 1:
            lv = merkle_levels_dev(engine, cur)
            trees.append(lv)
            roots.append(bytes(_host(engine, lv[-1][0]).tobytes()))
    return layers, trees, roots


def fold_chain(engine, code, n, challenges):
    """Fused coset-4 folds of the committed codeword with Basefold challenges r_0..r_{n-1}.

    Returns the list of folded codewords (layers 1 .. n/2) and the Merkle levels of each committed
    folded layer (1 .. n/2 - 1)."""
    layers_dev, trees_dev, _ = fold_chain_dev(engine, code, n, challenges)
    return [_host(engine, c) for c in layers_dev], [[_host(engine, lv) for lv in tr] for tr in trees_dev]


def gkr_tree_dev(engine, leaves):
    """Device-resident FracLogUp fraction tree on (num, den) Fp3 leaves -> list of device (m, 6) arrays."""
    xp = xp_of(engine)
    if isinstance(leaves, np.ndarray) or not hasattr(leaves, "__cuda_array_interface__"):
        cur = engine.dev(np.asarray(leaves, dtype=np.uint64).reshape(-1, 6))
    else:
        cur = xp.ascontiguousarray(leaves, dtype=xp.uint64).reshape(-1, 6)
    tree = [cur]
    while len(cur) > 1:
        cur = engine.fraction_layer(cur)
        tree.append(cur)
    return tree


def gkr_tree(engine, leaves):
    """FracLogUp fraction tree on (num, den) Fp3 leaves -> list of layers as (m, 6) arrays."""
    return [_host(engine, lv) for lv in gkr_tree_dev(engine, leaves)]


# ============================================================================ C4 cross-request batching
# True vectorized multi-request execution: B independent Relation 2 provers run in lock-step worker
# threads. Each heavy kernel invocation (RS encoding, coset Merkle trees, fold4, Basefold pair sums,
# GKR layer sumchecks, symbolic sumcheck rounds) is submitted to a `KernelRendezvous`; when every live
# prover is blocked on a submission, the rendezvous groups the pending calls by `(op, static shape)` and
# runs ONE batched `(B, ...)` kernel pass per group. Every request keeps its own Fiat-Shamir transcript,
# its own OS-CSPRNG masks and its own output buffers, so the containers are bit-for-bit the same objects a
# serial prover would emit; only the kernel launches are shared.
import contextvars as _contextvars  # noqa: E402
import threading as _threading  # noqa: E402
from collections import Counter as _Counter  # noqa: E402

_RDV = _contextvars.ContextVar("fpn_kernel_rendezvous", default=None)
_EXEC = _threading.local()
_INV4 = pow(4, P - 2, P)
_M32 = np.uint64(0xFFFFFFFF)


def active_rendezvous():
    """The `KernelRendezvous` of the calling prover thread (None outside a batch or inside an executor)."""
    if getattr(_EXEC, "busy", False):
        return None
    return _RDV.get()


def current_executor_rendezvous():
    """The `KernelRendezvous` whose batched executor is running on the calling thread (None otherwise)."""
    return getattr(_EXEC, "rdv", None) if getattr(_EXEC, "busy", False) else None


class _PySerialCtx:
    """Serialize GIL/CuPy-stream-heavy host sections across lock-step threads to prevent O(B^2) thrashing."""

    __slots__ = ("_lock",)

    def __init__(self):
        rdv = active_rendezvous()
        self._lock = rdv.py_lock if (rdv is not None and rdv.width > 1) else None

    def __enter__(self):
        if self._lock is not None:
            self._lock.acquire()
        return self

    def __exit__(self, *_exc):
        if self._lock is not None:
            self._lock.release()
        return False


def py_serial():
    return _PySerialCtx()


class _PySerialCtx:
    __slots__ = ("_lock",)

    def __init__(self):
        rdv = active_rendezvous()
        self._lock = rdv.py_lock if (rdv is not None and rdv.width > 1) else None

    def __enter__(self):
        if self._lock is not None:
            self._lock.acquire()

    def __exit__(self, *exc):
        if self._lock is not None:
            self._lock.release()


def py_serial():
    """Serialize heavy Python/CuPy-stream host work across batch threads to prevent O(B^2) GIL thrashing.
    NEVER hold across an `rdv.call(...)` rendezvous barrier."""
    return _PySerialCtx()


class _Call:
    __slots__ = ("op", "key", "payload", "result", "exc", "done")

    def __init__(self, op, key, payload):
        self.op, self.key, self.payload = op, key, payload
        self.result = self.exc = None
        self.done = False


_EXECUTORS = {}
_ITEM_BYTES = {}   # op -> fn(payload) estimating the device working set of one request in a batched pass


def _batch_budget_bytes(engine):
    """Device bytes one batched pass may use: `FPN_BATCH_VRAM_BYTES`, else 60% of free VRAM (host: unbounded)."""
    from ..runtime.budget import native_env_config

    env = native_env_config()["batch_vram_bytes"]
    if env:
        return int(env)
    if engine is None or not hasattr(engine, "cp"):
        return None
    try:
        # Cached pool blocks left after `free_all_blocks` are fragmented: only a quarter of them is counted for one
        # large batched pass (a 6-13 GB request cannot be carved out of scattered cached blocks).
        cp = engine.cp
        free, _ = cp.cuda.runtime.memGetInfo()
        pool = cp.get_default_memory_pool()
        avail = int(free) + pool.free_bytes() // 4
        lim = int(pool.get_limit())
        if lim > 0:
            avail = min(avail, max(0, lim - int(pool.total_bytes())) + pool.free_bytes() // 4)
        return int(avail * 0.60)
    except Exception:  # noqa: BLE001
        return 16 << 30


def _memory_sub_batches(engine, op, calls):
    """Split one batched group into the fewest equal-width sub-batches fitting the device budget."""
    est = _ITEM_BYTES.get(op)
    budget = _batch_budget_bytes(engine) if est is not None else None
    if budget is None or len(calls) == 1:
        return [calls]
    per = max(1, int(est(calls[0].payload)))
    width = max(1, min(len(calls), budget // per))
    n_sub = -(-len(calls) // width)
    width = -(-len(calls) // n_sub)
    return [calls[i:i + width] for i in range(0, len(calls), width)]


def batched_op(name):
    """Register `fn(engine, payloads) -> list[result]` as the batched executor of rendezvous op `name`."""
    def deco(fn):
        _EXECUTORS[name] = fn
        return fn
    return deco


def available_vram(engine):
    """Device bytes this process may still allocate: driver free + pool cache, capped by the CuPy pool limit
    (`CUPY_GPU_MEMORY_LIMIT` / `set_limit`) when several prover processes share one GPU."""
    if not hasattr(engine, "cp"):
        return 0
    cp = engine.cp
    free_bytes, _ = cp.cuda.runtime.memGetInfo()
    pool = cp.get_default_memory_pool()
    avail = int(free_bytes) + pool.free_bytes()
    lim = int(pool.get_limit())
    if lim > 0:
        avail = min(avail, max(0, lim - int(pool.used_bytes())))
    return avail


class KernelRendezvous:
    """Lock-step batching barrier for `n` independent prover threads sharing one engine."""

    def __init__(self, engine, n_participants: int):
        self.engine = engine
        self._cv = _threading.Condition(_threading.Lock())
        self.py_lock = _threading.Lock()
        self._active = int(n_participants)
        self.width = int(n_participants)
        self.available_vram = available_vram(engine)
        from ..runtime.budget import native_env_config

        self.sync_timings = self.available_vram > 0 and native_env_config()["batch_sync_timings"] == "1"
        self._pending: list[_Call] = []
        self.calls = _Counter()       # per op: number of per-request submissions
        self.launches = _Counter()    # per op: number of batched executor passes
        self.max_width = _Counter()   # per op: widest batch observed
        self.wall_s: dict[str, float] = {}
        self.shared: dict = {}        # batch-scoped scratch shared by batched executors (e.g. stacked sources)

    def call(self, op, key, payload):
        c = _Call(op, key, payload)
        with self._cv:
            self._pending.append(c)
            self._fire_locked()
            while not c.done:
                self._cv.wait()
        if c.exc is not None:
            raise c.exc
        return c.result

    def leave(self):
        with self._cv:
            self._active -= 1
            self._fire_locked()

    def _fire_locked(self):
        # Every live participant is blocked on exactly one pending call -> run them as batched passes.
        if not self._pending or len(self._pending) < self._active:
            return
        batch, self._pending = self._pending, []
        groups: dict = {}
        for c in batch:
            groups.setdefault((c.op, c.key), []).append(c)
        _EXEC.busy = True
        _EXEC.rdv = self
        try:
            _pool = self.engine.cp.get_default_memory_pool() if (self.engine is not None and hasattr(self.engine, "cp")) else None
            _HEAVY = ("commit", "commit_root", "commit_open", "encode", "encode_fold4", "merkle", "sumcheck_mat", "gkr_fused",
                      "gkr_prove", "gkr_leaves", "pcs_weight", "claim_values")
            for (op, _key), cs in groups.items():
                self.calls[op] += len(cs)
                try:
                    if _pool is not None and op in _HEAVY and _pool.free_bytes() >= (2 << 30):
                        # Return cached-but-fragmented blocks before a large pass when device memory (or this
                        # process' pool limit, when several prover processes share the GPU) runs low.
                        try:
                            _fv = self.engine.cp.cuda.runtime.memGetInfo()[0]
                        except Exception:
                            _fv = 0
                        _lim = int(_pool.get_limit())
                        if _fv < (8 << 30) or (_lim and _pool.total_bytes() + (4 << 30) > _lim):
                            _pool.free_all_blocks()
                    subs = _memory_sub_batches(self.engine, op, cs)
                    for sub in subs:
                        self.launches[op] += 1
                        self.max_width[op] = max(self.max_width[op], len(sub))
                        if self.sync_timings:
                            self.engine.cp.cuda.get_current_stream().synchronize()
                        t_op0 = time.perf_counter()
                        results = _EXECUTORS[op](self.engine, [c.payload for c in sub])
                        if self.sync_timings:
                            self.engine.cp.cuda.get_current_stream().synchronize()
                        self.wall_s[op] = self.wall_s.get(op, 0.0) + (time.perf_counter() - t_op0)
                        for c, r in zip(sub, results, strict=True):
                            c.result = r
                        del results
                        if _pool is not None and len(subs) > 1 and _pool.free_bytes() >= (4 << 30):
                            try:
                                if self.engine.cp.cuda.runtime.memGetInfo()[0] < (8 << 30):
                                    _pool.free_all_blocks()
                            except Exception:
                                pass
                except BaseException as exc:  # noqa: BLE001  (propagate to every caller of the group)
                    for c in cs:
                        c.exc = exc
                for c in cs:
                    c.done = True
        finally:
            _EXEC.busy = False
            _EXEC.rdv = None
        self._cv.notify_all()

    def stats(self) -> dict:
        return {
            op: {
                "calls": self.calls[op],
                "launches": self.launches[op],
                "max_width": self.max_width[op],
                "wall_s": round(self.wall_s.get(op, 0.0), 4),
            }
            for op in sorted(self.calls)
        }


def run_lockstep_batch(engine, fns, *, rendezvous: KernelRendezvous | None = None):
    """Run zero-argument callables `fns` (one per request) in lock-step threads sharing batched kernels.

    Returns `(results, rendezvous)`; re-raises the first participant exception after all threads finish."""
    rdv = rendezvous or KernelRendezvous(engine, len(fns))
    results: list = [None] * len(fns)
    errors: list = [None] * len(fns)

    def worker(i, fn):
        token = _RDV.set(rdv)
        try:
            results[i] = fn()
        except BaseException as exc:  # noqa: BLE001
            errors[i] = exc
        finally:
            _RDV.reset(token)
            rdv.leave()

    threads = []
    for i, fn in enumerate(fns):
        ctx = _contextvars.copy_context()
        t = _threading.Thread(target=ctx.run, args=(worker, i, fn), name=f"fpn-batch-{i}", daemon=True)
        threads.append(t)
        t.start()
    for t in threads:
        t.join()
    rdv.shared.clear()
    for exc in errors:
        if exc is not None:
            raise exc
    return results, rdv


# ---------------------------------------------------------------------------- xp-generic Fp3 arithmetic
def _xp_of_array(a):
    return np if isinstance(a, np.ndarray) or not hasattr(a, "__cuda_array_interface__") else __import__("cupy")


def _base_ops(xp):
    if xp is np:
        from .field import CPU
        return CPU.mul, CPU.add, CPU.sub
    from . import field_gpu as FG
    return FG._mul, FG._add, FG._sub


def _c3(xp, a, axis=-1):
    """Split an Fp3 array into its three limb views along `axis`."""
    assert axis == -1
    return a[..., 0], a[..., 1], a[..., 2]


def _e_mul(ops, a, b):
    mul, add, _ = ops
    a0, a1, a2 = a
    b0, b1, b2 = b
    t0 = add(mul(a1, b2), mul(a2, b1))
    c0 = add(mul(a0, b0), add(t0, t0))
    t1 = mul(a2, b2)
    c1 = add(add(mul(a0, b1), mul(a1, b0)), add(t1, t1))
    c2 = add(add(mul(a0, b2), mul(a1, b1)), mul(a2, b0))
    return c0, c1, c2


def _e_add(ops, a, b):
    return tuple(ops[1](x, y) for x, y in zip(a, b))


def _e_sub(ops, a, b):
    return tuple(ops[2](x, y) for x, y in zip(a, b))


def _e_scale_base(ops, a, s):
    return tuple(ops[0](x, s) for x in a)


def _e_pow(ops, a, e):
    r, b = None, a
    while e:
        if e & 1:
            r = b if r is None else _e_mul(ops, r, b)
        e >>= 1
        if e:
            b = _e_mul(ops, b, b)
    return r


def _per_b_const(xp, vals, ndim):
    """Per-request Fp3 constants (B tuples) -> limb arrays broadcastable against (B, ...) of rank `ndim`."""
    arr = np.asarray([[int(x) % P for x in v] for v in vals], dtype=np.uint64)
    shape = (len(vals),) + (1,) * (ndim - 1)
    return tuple(xp.asarray(arr[:, i].reshape(shape)) for i in range(3))


def segmented_sum(xp, a):
    """Exact Goldilocks sum of a (B, n) uint64 array along axis 1 -> list of B Python ints."""
    if a.shape[1] == 0:
        return [0] * a.shape[0]
    lo = (a & _M32).sum(axis=1, dtype=np.uint64)
    hi = (a >> np.uint64(32)).sum(axis=1, dtype=np.uint64)
    if xp is not np:
        lo, hi = lo.get(), hi.get()
    return [((int(h) << 32) + int(l)) % P for h, l in zip(hi, lo)]


def segmented_esum(xp, comps):
    """Fp3 limb triple of (B, ...) arrays -> list of B Fp3 tuples (sum over all trailing axes)."""
    sums = [segmented_sum(xp, c.reshape(c.shape[0], -1)) for c in comps]
    return [tuple(s[b] for s in sums) for b in range(len(sums[0]))]


def pow_table_xp(xp, w, n):
    """[w^0 .. w^(n-1)] on the array module `xp` built by log2(n) vectorized doublings."""
    mul = _base_ops(xp)[0]
    out = xp.ones(1, dtype=np.uint64)
    while len(out) < n:
        step = xp.asarray(np.uint64(pow(int(w), len(out), P)))
        out = xp.concatenate([out, mul(out, step)])
    return out[:n]


def eq_table_batch(xp, pts):
    """eq(r_b, x) tables for B points of equal length k -> (B, 2^k, 3) (variable 0 = least significant bit)."""
    ops = _base_ops(xp)
    B = len(pts)
    t = (xp.ones((B, 1), dtype=np.uint64), xp.zeros((B, 1), dtype=np.uint64), xp.zeros((B, 1), dtype=np.uint64))
    k = len(pts[0]) if B else 0
    for j in range(k):
        r = _per_b_const(xp, [p[j] for p in pts], 2)
        one_m = _per_b_const(xp, [((1 - p[j][0]) % P, (-p[j][1]) % P, (-p[j][2]) % P) for p in pts], 2)
        a = _e_mul(ops, t, one_m)
        b = _e_mul(ops, t, r)
        t = tuple(xp.concatenate([x, y], axis=1) for x, y in zip(a, b))
    return xp.stack(t, axis=-1)


# ---------------------------------------------------------------------------- batched kernels
def mobius_batch(engine, cells):
    """Batched Mobius (zeta^-1) transform of (B, N, 3): log2(N) vectorized passes covering all B rows."""
    xp = xp_of(engine)
    data = xp.array(cells, dtype=np.uint64)
    B, N = data.shape[0], data.shape[1]
    sub = _base_ops(xp)[2]
    bit = 1
    while bit < N:
        v = data.reshape(B, N // (2 * bit), 2, bit, 3)
        v[:, :, 1] = sub(v[:, :, 1], v[:, :, 0])
        bit <<= 1
    return data


def _ntt_rows_budgeted(engine, rows):
    """`engine.ntt_rows` over all rows at once (in-place chunked if the batch exceeds the device budget)."""
    from ..runtime.budget import native_env_config

    xp = xp_of(engine)
    r, L = rows.shape
    raw_b = native_env_config()["batch_ntt_bytes"]
    if raw_b:
        budget = int(raw_b)
    elif xp is np:
        budget = 8 << 30
    else:
        budget = min(max(8 << 30, available_vram(engine) * 50 // 100), 36 << 30)
    max_rows = r if xp is np else max(1, min(r, budget // max(1, L * 8 * 2)))
    if max_rows >= r:
        return engine.ntt_rows(rows)
    for s in range(0, r, max_rows):
        rows[s:s + max_rows] = engine.ntt_rows(rows[s:s + max_rows])
    return rows


LDE_MIN_LOG = 10
MOBIUS_TILE_LOG = 10   # (2^m << c) Cubic cells per shared-memory tile: <= 24 KiB


def mobius_plan(log_n):
    """Pass plan [(s, m, c)] of `mobius_pass` covering hypercube stages 0 .. log_n - 1 (any split is exact)."""
    passes = -(-log_n // MOBIUS_TILE_LOG)
    sizes = [log_n // passes + (1 if i < log_n % passes else 0) for i in range(passes)]
    plan, s = [], 0
    for m in sizes:
        c = max(0, min(s, MOBIUS_TILE_LOG - m, COLS_LOG_MAX))
        plan.append((s, m, c))
        s += m
    return plan


def _lde_twiddles(engine, log_n):
    """(tlo, thi) with w_L^c = thi[c >> lo_bits] * tlo[c & (2^lo_bits - 1)], L = 8 * 2^log_n."""
    key = ("lde", log_n)
    hit = engine._tw.get(key)
    if hit is not None:
        return hit
    w = root_of_unity(RATE << log_n)
    lo_bits = min(12, log_n)
    tlo = np.empty(1 << lo_bits, dtype=np.uint64)
    cur = 1
    for j in range(1 << lo_bits):
        tlo[j] = cur
        cur = cur * w % P
    step = pow(w, 1 << lo_bits, P)
    thi = np.empty(1 << (log_n - lo_bits), dtype=np.uint64)
    cur = 1
    for h in range(len(thi)):
        thi[h] = cur
        cur = cur * step % P
    hit = (engine.cp.asarray(tlo), engine.cp.asarray(thi), lo_bits)
    engine._tw[key] = hit
    return hit


def _encode_lde_cuda(engine, cells):
    """Fused CUDA rate-1/8 LDE of (B, N, 3) cells: tiled Mobius + 8 coset rows per limb + length-N Bailey NTTs +
    shared-memory interleave.  Bit-identical to the zero-padded length-8N NTT (`_encode_lde_reference`)."""
    cp = engine.cp
    B, N = int(cells.shape[0]), int(cells.shape[1])
    log_n = N.bit_length() - 1
    data = cp.array(cells, dtype=np.uint64, order="C")
    for i, (s, m, c) in enumerate(mobius_plan(log_n)):
        threads = min(engine.block, 1 << (m + c - 1))
        engine.k["mobius_pass"]((N >> (m + c), B), (threads,),
                                (data, np.int32(log_n), np.int32(s), np.int32(m), np.int32(c)),
                                shared_mem=24 * ((1 << m) << c))
    tlo, thi, lo_bits = _lde_twiddles(engine, log_n)
    rows = cp.empty((B * 3 * RATE, N), dtype=np.uint64)
    blk = engine.block
    engine.k["lde_coset_rows"](((N + blk - 1) // blk, B), (blk,),
                               (data, rows, tlo, thi, np.int32(log_n), np.int32(lo_bits)))
    del data
    engine.ntt_rows_bitrev_inplace(rows)          # rows hold bit-reversed coset rows -> in-place NTT
    code = cp.empty((B, RATE * N, 3), dtype=np.uint64)
    engine.k["lde_interleave"]((N // 64, B), (256,), (rows, code, np.int32(log_n)))
    del rows
    return code


def _encode_lde_reference(engine, cells):
    xp = xp_of(engine)
    B, N = cells.shape[0], cells.shape[1]
    coeffs = mobius_batch(engine, cells)
    L = RATE * N
    rows = xp.zeros((B, 3, L), dtype=np.uint64)
    rows[:, :, :N] = coeffs.transpose(0, 2, 1)
    del coeffs
    ntt = _ntt_rows_budgeted(engine, rows.reshape(3 * B, L))
    del rows
    ntt_3d = ntt.reshape(B, 3, L)
    return xp.ascontiguousarray(ntt_3d.transpose(0, 2, 1))


def encode_codeword_batch_dev(engine, cells):
    """(B, N, 3) message cells -> (B, 8 N, 3) rate-1/8 RS codewords (fused CUDA LDE for N >= 2^10)."""
    if hasattr(engine, "cp") and "lde_coset_rows" in getattr(engine, "k", ()) and int(cells.shape[1]) >= (1 << LDE_MIN_LOG):
        return _encode_lde_cuda(engine, cells)
    return _encode_lde_reference(engine, cells)


def build_batched_coset_merkle_trees(engine, codes):
    """Coset-4 BLAKE2b Merkle trees of B codewords (B, L, 3) in ONE leaf pass + ONE pass per level.

    The codewords are interleaved quarter-major so that leaf `b * q + j` hashes coset j of codeword b and
    sibling pairs never straddle two requests. Returns levels as (B, m, 32) arrays (leaves first)."""
    xp = xp_of(engine)
    B, L = codes.shape[0], codes.shape[1]
    q = L // 4
    if xp is not np and "merkle_leaf_blake2b_batch" in getattr(engine, "k", ()):
        codes = xp.ascontiguousarray(codes)
        level = xp.empty((B * q, 32), dtype=np.uint8)
        engine.k["merkle_leaf_blake2b_batch"](((q + engine.block - 1) // engine.block, B), (engine.block,),
                                              (codes, level, np.uint64(q)))
    else:
        inter = xp.ascontiguousarray(codes.reshape(B, 4, q, 3).transpose(1, 0, 2, 3)).reshape(4 * B * q, 3)
        level = engine.merkle_leaves(inter)
        del inter
    levels = [level.reshape(B, q, 32)]
    m = q
    while m > 1:
        level = engine.merkle_layer(level)
        m //= 2
        levels.append(level.reshape(B, m, 32))
    return levels


def fold4_batch(engine, codes, inv_omega, inv_iota, ra, rb):
    """Fused coset-4 fold of B codewords (B, L, 3) with per-request challenges ra[b], rb[b] (exactly the
    `fold4_fp3` kernel arithmetic, vectorized over the whole batch)."""
    xp = xp_of(engine)
    if xp is not np and "fold4_batch_fp3" in getattr(engine, "k", ()):
        batch, length, _ = codes.shape
        quarter = length // 4
        out = xp.empty((batch, quarter, 3), dtype=np.uint64)
        ch = xp.asarray(np.asarray([(*a, *b) for a, b in zip(ra, rb)], dtype=np.uint64))
        grid, block = engine._grid(quarter)
        engine.k["fold4_batch_fp3"](
            (grid[0], batch), block,
            (codes, out, ch, np.uint64(inv_omega), np.uint64(inv_iota), np.uint64(quarter)),
        )
        return out
    ops = _base_ops(xp)
    B, L = codes.shape[0], codes.shape[1]
    q = L // 4
    v = xp.asarray(codes).reshape(B, 4, q, 3)
    v0, v1, v2, v3 = (_c3(xp, v[:, k]) for k in range(4))
    a = _e_sub(ops, v0, v2)
    tb = _e_scale_base(ops, _e_sub(ops, v1, v3), xp.asarray(np.uint64(inv_iota)))
    s0 = _e_add(ops, _e_add(ops, v0, v1), _e_add(ops, v2, v3))
    s1 = _e_add(ops, a, tb)
    s2 = _e_sub(ops, _e_add(ops, v0, v2), _e_add(ops, v1, v3))
    s3 = _e_sub(ops, a, tb)
    x_inv = pow_table_xp(xp, inv_omega, q)
    c0 = xp.full(q, np.uint64(_INV4), dtype=np.uint64)
    c1 = ops[0](c0, x_inv)
    c2 = ops[0](c1, x_inv)
    c3 = ops[0](c2, x_inv)
    f0 = _e_scale_base(ops, s0, c0)
    f1 = _e_scale_base(ops, s1, c1)
    f2 = _e_scale_base(ops, s2, c2)
    f3 = _e_scale_base(ops, s3, c3)
    rab = [tuple(int(x) for x in _host_fp3_mul(a_, b_)) for a_, b_ in zip(ra, rb)]
    RA, RB, RAB = (_per_b_const(xp, vals, 2) for vals in (ra, rb, rab))
    out = _e_add(ops, _e_add(ops, f0, _e_mul(ops, RA, f1)), _e_add(ops, _e_mul(ops, RB, f2), _e_mul(ops, RAB, f3)))
    return xp.stack(out, axis=-1)


def _host_fp3_mul(a, b):
    from .field import hmul
    return hmul(tuple(int(x) for x in a), tuple(int(x) for x in b))


def pair_sumcheck_terms_batch(xp, f, w):
    """Degree-2 Basefold round sums for B stacked (B, n, 3) (f, w) pairs -> per request [s(0), s(1), s(2)]."""
    ops = _base_ops(xp)
    f0, f1 = _c3(xp, f[:, 0::2]), _c3(xp, f[:, 1::2])
    w0, w1 = _c3(xp, w[:, 0::2]), _c3(xp, w[:, 1::2])
    f2 = _e_sub(ops, _e_add(ops, f1, f1), f0)
    w2 = _e_sub(ops, _e_add(ops, w1, w1), w0)
    sums = [segmented_esum(xp, _e_mul(ops, u, v)) for u, v in ((f0, w0), (f1, w1), (f2, w2))]
    return [[sums[t][b] for t in range(3)] for b in range(f.shape[0])]


def halve_batch(xp, f, rs):
    """Fix the lowest variable of B stacked (B, n, 3) vectors at per-request challenges rs[b]."""
    ops = _base_ops(xp)
    f0, f1 = _c3(xp, f[:, 0::2]), _c3(xp, f[:, 1::2])
    R = _per_b_const(xp, rs, 2)
    return xp.stack(_e_add(ops, f0, _e_mul(ops, R, _e_sub(ops, f1, f0))), axis=-1)


def gkr_tree_batch(engine, leaves):
    """FracLogUp fraction trees of B stacked (B, m, 6) leaf arrays: ONE `fraction_layer` pass per level."""
    xp = xp_of(engine) if engine is not None else _xp_of_array(leaves)
    B, m = leaves.shape[0], leaves.shape[1]
    cur = xp.ascontiguousarray(xp.asarray(leaves, dtype=np.uint64)).reshape(B * m, 6)
    tree = [cur.reshape(B, m, 6)]
    while m > 1:
        if engine is not None and hasattr(engine, "fraction_layer"):
            cur = xp.asarray(engine.fraction_layer(cur))
        else:
            ops = _base_ops(xp)
            nl, dl = _c3(xp, cur[0::2, :3]), _c3(xp, cur[0::2, 3:])
            nr, dr = _c3(xp, cur[1::2, :3]), _c3(xp, cur[1::2, 3:])
            num = _e_add(ops, _e_mul(ops, nl, dr), _e_mul(ops, nr, dl))
            den = _e_mul(ops, dl, dr)
            cur = xp.concatenate([xp.stack(num, axis=-1), xp.stack(den, axis=-1)], axis=1)
        m //= 2
        tree.append(cur.reshape(B, m, 6))
    return tree


def gkr_round_batch(xp, cols, alphas):
    """FracLogUp-GKR layer round for B stacked column sets (w, nl, dl, nr, dr), each (B, 2h, 3), with
    per-request alpha -> per request the four samples t = 0..3 (same values as `_gkr_round_host`)."""
    ops = _base_ops(xp)
    c0 = [_c3(xp, c[:, 0::2]) for c in cols]
    c1 = [_c3(xp, c[:, 1::2]) for c in cols]
    diff = [_e_sub(ops, b, a) for a, b in zip(c0, c1)]
    A = _per_b_const(xp, alphas, 2)
    per_t = []
    cur = list(c0)
    for t in range(4):
        if t == 1:
            cur = list(c1)
        elif t >= 2:
            cur = [_e_add(ops, x, d) for x, d in zip(cur, diff)]
        w, nl, dl, nr, dr = cur
        num = _e_add(ops, _e_mul(ops, nl, dr), _e_mul(ops, nr, dl))
        comb = _e_add(ops, num, _e_mul(ops, A, _e_mul(ops, dl, dr)))
        per_t.append(segmented_esum(xp, _e_mul(ops, w, comb)))
    return [[per_t[t][b] for t in range(4)] for b in range(cols[0].shape[0])]


def stacked_base(arrs):
    """If `arrs[b]` are exactly the consecutive rows `base[b]` of one device array (as produced by the batched
    operators), return `base` (zero-copy stacking); else None."""
    if len(arrs) < 2:
        return None
    b0 = getattr(arrs[0], "base", None)
    if b0 is None or not hasattr(b0, "__cuda_array_interface__") or b0.shape[0] != len(arrs) or b0.dtype != np.uint64:
        return None
    st = b0.strides[0]
    p0 = b0.data.ptr
    for i, a in enumerate(arrs):
        if getattr(a, "base", None) is not b0 or a.data.ptr != p0 + i * st or a.shape != b0.shape[1:]:
            return None
    return b0


def _stack_payload(xp, arrs):
    if len(arrs) == 1:
        return xp.asarray(arrs[0], dtype=np.uint64)[None, ...]
    base = stacked_base(arrs) if xp is not np else None
    if base is not None:
        return base
    return xp.stack([xp.asarray(a, dtype=np.uint64) for a in arrs])


@batched_op("commit")
def _exec_commit(engine, payloads):
    xp = xp_of(engine)
    cells = _stack_payload(xp, [p.reshape(-1, 3) for p in payloads])
    if xp is not np and int(cells.max()) >= P:
        raise ValueError("noncanonical field element in data_cells")
    codes = encode_codeword_batch_dev(engine, cells)
    del cells
    levels = build_batched_coset_merkle_trees(engine, codes)
    return [(codes[b], [lv[b] for lv in levels]) for b in range(len(payloads))]


@batched_op("commit_root")
def _exec_commit_root(engine, payloads):
    xp = xp_of(engine)
    cells = _stack_payload(xp, [p.reshape(-1, 3) for p in payloads])
    if xp is not np and int(cells.max()) >= P:
        raise ValueError("noncanonical field element in data_cells")
    codes = encode_codeword_batch_dev(engine, cells)
    del cells
    levels = build_batched_coset_merkle_trees(engine, codes)
    top = _host(engine, levels[-1])
    roots = [bytes(np.asarray(top[b, 0], dtype=np.uint8).tobytes()) for b in range(len(payloads))]
    del codes, levels
    return roots


@batched_op("commit_open")
def _exec_commit_open(engine, payloads):
    xp = xp_of(engine)
    cells = _stack_payload(xp, [p[0].reshape(-1, 3) for p in payloads])
    codes = encode_codeword_batch_dev(engine, cells)
    del cells
    levels = build_batched_coset_merkle_trees(engine, codes)
    top = _host(engine, levels[-1])
    positions = [np.asarray(p[1], dtype=np.int64) for p in payloads]
    pos = xp.asarray(np.concatenate(positions))
    batches = xp.asarray(np.repeat(np.arange(len(payloads)), [len(p) for p in positions]))
    idx = pos[:, None] + xp.arange(4)[None, :] * (codes.shape[1] // 4)
    vals = _host(engine, codes[batches[:, None], idx])
    sibs = [_host(engine, lv[batches, (pos >> d) ^ 1]) for d, lv in enumerate(levels[:-1])]
    out = []
    offset = 0
    for b, pos_b in enumerate(positions):
        end = offset + len(pos_b)
        root = top[b, 0].tobytes()
        paths = [[level[q].tobytes() for level in sibs] for q in range(offset, end)]
        out.append((root, vals[offset:end], paths))
        offset = end
    del codes, levels
    return out


@batched_op("encode")
def _exec_encode(engine, payloads):
    xp = xp_of(engine)
    codes = encode_codeword_batch_dev(engine, _stack_payload(xp, [p.reshape(-1, 3) for p in payloads]))
    return [codes[b] for b in range(len(payloads))]


@batched_op("encode_fold4")
def _exec_encode_fold4(engine, payloads):
    xp = xp_of(engine)
    _, inv_omega, inv_iota, _, _ = payloads[0]
    cells = _stack_payload(xp, [p[0].reshape(-1, 3) for p in payloads])
    codes = encode_codeword_batch_dev(engine, cells)
    del cells
    if xp is not np:
        from . import field_gpu as FG
        out = FG.GpuBackend.fold4_rows_batch(codes, inv_omega, inv_iota, [p[3] for p in payloads], [p[4] for p in payloads])
    else:
        out = fold4_batch(engine, codes, inv_omega, inv_iota, [p[3] for p in payloads], [p[4] for p in payloads])
    del codes
    if xp is not np and out.shape[1] >= (1 << 25):
        out = _host(engine, out)
    return [out[b] for b in range(len(payloads))]


@batched_op("merkle")
def _exec_merkle(engine, payloads):
    xp = xp_of(engine)
    levels = build_batched_coset_merkle_trees(engine, _stack_payload(xp, payloads))
    if xp is not np and isinstance(payloads[0], np.ndarray) and int(payloads[0].shape[0]) >= (1 << 25):
        out_h = [[_host(engine, lv[b]) for lv in levels] for b in range(len(payloads))]
        del levels
        return out_h
    return [[lv[b] for lv in levels] for b in range(len(payloads))]


@batched_op("fold4")
def _exec_fold4(engine, payloads):
    xp = xp_of(engine)
    _, inv_omega, inv_iota, _, _ = payloads[0]
    if xp is not np:
        if len(payloads) == 1 and hasattr(engine, "fold4"):
            p0 = payloads[0]
            return [engine.fold4(p0[0], inv_omega, inv_iota, p0[3], p0[4])]
        from . import field_gpu as FG
        codes = _stack_payload(xp, [p[0] for p in payloads])
        out = FG.GpuBackend.fold4_rows_batch(codes, inv_omega, inv_iota, [p[3] for p in payloads], [p[4] for p in payloads])
        return [out[b] for b in range(len(payloads))]
    codes = _stack_payload(xp, [p[0] for p in payloads])
    out = fold4_batch(engine, codes, inv_omega, inv_iota, [p[3] for p in payloads], [p[4] for p in payloads])
    return [out[b] for b in range(len(payloads))]


@batched_op("pair_sc")
def _exec_pair_sc(engine, payloads):
    xp = _xp_of_array(payloads[0][0])
    f = _stack_payload(xp, [p[0] for p in payloads])
    w = _stack_payload(xp, [p[1] for p in payloads])
    if _has_fused(engine, xp):
        return pair_sumcheck_terms_batch_fused(engine, f, w)
    return pair_sumcheck_terms_batch(xp, f, w)


@batched_op("halve")
def _exec_halve(engine, payloads):
    xp = _xp_of_array(payloads[0][0])
    if xp is not np:
        if len(payloads) == 1 and engine is not None and hasattr(engine, "halve"):
            return [engine.halve(payloads[0][0], payloads[0][1])]
        from . import field_gpu as FG
        out = FG.GpuBackend.halve_rows_batch(_stack_payload(xp, [p[0] for p in payloads]), [p[1] for p in payloads])
        return [out[b] for b in range(len(payloads))]
    out = halve_batch(xp, _stack_payload(xp, [p[0] for p in payloads]), [p[1] for p in payloads])
    return [out[b] for b in range(len(payloads))]


def _array_key(a):
    return (tuple(a.shape), "np" if isinstance(a, np.ndarray) else "dev")


def encode_codeword_auto(engine, cells):
    """`encode_codeword_dev`, batched across lock-step requests when a rendezvous is active."""
    rdv = active_rendezvous()
    if rdv is None:
        return encode_codeword_dev(engine, cells)
    return rdv.call("encode", ("encode", len(cells)), cells)


def encode_and_fold4_auto(engine, cells, inv_omega: int, inv_iota: int, ra, rb):
    """Fused `encode_codeword` + `fold4` so layer-0 `8*2^n` codewords shrink 4x before returning."""
    rdv = active_rendezvous()
    if rdv is None:
        code = encode_codeword_dev(engine, cells)
        out = engine.fold4(code, inv_omega, inv_iota, ra, rb)
        del code
        return out
    return rdv.call("encode_fold4", ("encode_fold4", len(cells), int(inv_omega), int(inv_iota)),
                    (cells, inv_omega, inv_iota, tuple(ra), tuple(rb)))


def merkle_levels_auto(engine, code):
    rdv = active_rendezvous()
    if rdv is None:
        return merkle_levels_dev(engine, code)
    return rdv.call("merkle", ("merkle", len(code)), code)


def fold4_auto(engine, code, inv_omega, inv_iota, ra, rb):
    rdv = active_rendezvous()
    if rdv is None:
        return engine.fold4(code, inv_omega, inv_iota, ra, rb)
    return rdv.call("fold4", ("fold4", len(code), int(inv_omega), int(inv_iota)),
                    (code, inv_omega, inv_iota, tuple(ra), tuple(rb)))


def _nbytes(a):
    return int(np.prod(np.shape(a))) * 8


_ITEM_BYTES.update({
    "commit": lambda p: _nbytes(p) * (1 + 2 * RATE) + (RATE * len(p) // 4) * 48,
    "commit_root": lambda p: _nbytes(p) * (1 + 2 * RATE) + (RATE * len(p) // 4) * 48,
    "commit_open": lambda p: _nbytes(p[0]) * (1 + 2 * RATE) + (RATE * len(p[0]) // 4) * 48,
    "encode": lambda p: _nbytes(p) * (1 + 2 * RATE),
    "encode_fold4": lambda p: _nbytes(p[0]) * (1 + 2 * RATE),
    "merkle": lambda p: _nbytes(p) * 2 + (len(p) // 4) * 48,
    "fold4": lambda p: _nbytes(p[0]) * 3,
    "pair_sc": lambda p: (_nbytes(p[0]) + _nbytes(p[1])) * 4,
    "halve": lambda p: _nbytes(p[0]) * 3,
})


def _fused_segment_sums(engine, terms, rows, nb, h):
    """(rows * nb * h, 3) per-pair term array (row-major in t, then request) -> per request `rows` Fp3 sums."""
    t4 = terms.reshape(rows, nb, h, 3)
    limbs = [segmented_sum(engine.cp, engine.cp.ascontiguousarray(t4[..., l]).reshape(rows * nb, h))
             for l in range(3)]
    return [[(limbs[0][t * nb + b], limbs[1][t * nb + b], limbs[2][t * nb + b]) for t in range(rows)]
            for b in range(nb)]


def gkr_round_batch_fused(engine, cols, alphas):
    """GPU path of `gkr_round_batch`: TWO `gkr_round_terms` launches over the stacked batch (alpha = 0, 1;
    the round polynomial is affine in alpha) + one segmented reduction, instead of B serial rounds."""
    cp = engine.cp
    nb, n2 = cols[0].shape[0], cols[0].shape[1]
    h = n2 // 2
    pairs = nb * h
    flat = [cp.ascontiguousarray(c).reshape(nb * n2, 3) for c in cols]
    g, b = engine._grid(pairs)
    sums = []
    for alpha in ((0, 0, 0), (1, 0, 0)):
        terms = cp.empty((4 * pairs, 3), dtype=np.uint64)
        engine.k["gkr_round_terms"](g, b, (*flat, cp.asarray(np.array(alpha, dtype=np.uint64)), terms,
                                           np.uint64(pairs)))
        sums.append(_fused_segment_sums(engine, terms, 4, nb, h))
    from .field import hadd, hmul, hsub
    return [[hadd(sums[0][i][t], hmul(alphas[i], hsub(sums[1][i][t], sums[0][i][t]))) for t in range(4)]
            for i in range(nb)]


def pair_sumcheck_terms_batch_fused(engine, f, w):
    """GPU path of `pair_sumcheck_terms_batch`: ONE `basefold_round_terms` launch over the stacked batch."""
    cp = engine.cp
    nb, n = f.shape[0], f.shape[1]
    h = n // 2
    pairs = nb * h
    terms = cp.empty((3 * pairs, 3), dtype=np.uint64)
    g, b = engine._grid(pairs)
    engine.k["basefold_round_terms"](g, b, (cp.ascontiguousarray(f).reshape(nb * n, 3),
                                            cp.ascontiguousarray(w).reshape(nb * n, 3), terms, np.uint64(pairs)))
    return _fused_segment_sums(engine, terms, 3, nb, h)


def _has_fused(engine, xp):
    return xp is not np and engine is not None and hasattr(engine, "k") and hasattr(engine, "cp")
