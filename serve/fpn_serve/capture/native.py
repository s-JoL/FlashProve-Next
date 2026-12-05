# SPDX-License-Identifier: Apache-2.0
"""Thin ``ctypes`` bindings used by the zero-GIL capture paths (stdlib only; no compiler, no torch at import time).

* :class:`CudaRt` -- the CUDA runtime that the process already loaded (torch's ``libcudart``), for
  ``cudaHostRegister``/``cudaHostUnregister`` (R1 pinned page arena), ``cudaMemcpyAsync`` (R1 direct page DMA) and
  ``cudaLaunchHostFunc`` (R2 completion doorbell).
* :class:`HostDoorbell` -- a POSIX semaphore whose *native* ``sem_post`` is handed to ``cudaLaunchHostFunc``: the CUDA
  callback thread never touches Python or the GIL (and never calls a CUDA API), while the sink thread blocks in
  ``sem_timedwait`` with the GIL released.  ``ring()`` from Python goes through ``PyDLL`` (keeps the GIL: no hand-off on
  the engine thread).  :class:`PyDoorbell` is the portable fallback (threading only; no device callback).

Nothing in here waits on the device from Python: completion is observed only through the doorbell + ``Event.query``.
"""
from __future__ import annotations

import ctypes
import ctypes.util
import sys
import threading
import time
from typing import Any, Optional

__all__ = ["CudaRt", "HostDoorbell", "PyDoorbell", "make_doorbell", "cudart"]

CUDA_MEMCPY_D2H = 2
CUDA_HOST_REGISTER_DEFAULT = 0

_KEEPALIVE: list[Any] = []          # semaphores referenced by host callbacks that may still be queued: never freed


def _loaded_library_path(fragment: str) -> Optional[str]:
    try:
        with open("/proc/self/maps", encoding="utf-8") as f:
            for line in f:
                parts = line.split()
                if len(parts) >= 6 and fragment in parts[-1]:
                    return parts[-1]
    except OSError:
        return None
    return None


class CudaRt:
    """The process's CUDA runtime (the copy torch loaded, so stream/pointer handles are shared)."""

    def __init__(self, lib: Any) -> None:
        self.lib = lib
        v, p, sz, i = ctypes.c_void_p, ctypes.c_void_p, ctypes.c_size_t, ctypes.c_int
        lib.cudaHostRegister.argtypes = [p, sz, ctypes.c_uint]
        lib.cudaHostRegister.restype = i
        lib.cudaHostUnregister.argtypes = [p]
        lib.cudaHostUnregister.restype = i
        lib.cudaMemcpyAsync.argtypes = [p, p, sz, i, v]
        lib.cudaMemcpyAsync.restype = i
        lib.cudaLaunchHostFunc.argtypes = [v, p, p]
        lib.cudaLaunchHostFunc.restype = i
        lib.cudaSetDevice.argtypes = [i]
        lib.cudaSetDevice.restype = i
        lib.cudaGetLastError.restype = i

    @classmethod
    def load(cls) -> Optional["CudaRt"]:
        path = _loaded_library_path("libcudart.so")
        cands = [path] if path else []
        found = ctypes.util.find_library("cudart")
        if found:
            cands.append(found)
        for c in cands:
            try:
                return cls(ctypes.CDLL(c))
            except (OSError, AttributeError):
                continue
        return None

    def host_register(self, ptr: int, nbytes: int) -> int:
        rc = int(self.lib.cudaHostRegister(ptr, nbytes, CUDA_HOST_REGISTER_DEFAULT))
        if rc:
            self.lib.cudaGetLastError()                 # clear the sticky-free error so torch does not see it later
        return rc

    def host_unregister(self, ptr: int) -> int:
        rc = int(self.lib.cudaHostUnregister(ptr))
        if rc:
            self.lib.cudaGetLastError()
        return rc

    def memcpy_d2h_async(self, dst: int, src: int, nbytes: int, stream: int) -> int:
        return int(self.lib.cudaMemcpyAsync(dst, src, nbytes, CUDA_MEMCPY_D2H, stream))

    def launch_host_func(self, stream: int, fn: int, data: int) -> int:
        return int(self.lib.cudaLaunchHostFunc(stream, fn, data))

    def set_device(self, index: int) -> int:
        return int(self.lib.cudaSetDevice(index))


_CUDART: list[Optional[CudaRt]] = []


def cudart() -> Optional[CudaRt]:
    """The loaded CUDA runtime, or ``None`` (no CUDA / not Linux): callers then keep the legacy path."""
    if not _CUDART:
        _CUDART.append(CudaRt.load() if sys.platform.startswith("linux") else None)
    return _CUDART[0]


class _Timespec(ctypes.Structure):
    _fields_ = [("tv_sec", ctypes.c_long), ("tv_nsec", ctypes.c_long)]


class HostDoorbell:
    """Counting POSIX semaphore; ``post_fn``/``sem_ptr`` are what a ``cudaLaunchHostFunc`` callback needs."""

    native = True

    def __init__(self) -> None:
        libc_path = ctypes.util.find_library("c") or "libc.so.6"
        self._libc = ctypes.CDLL(libc_path, use_errno=True)          # releases the GIL while blocked in sem_timedwait
        self._libc_gil = ctypes.PyDLL(libc_path)                    # keeps the GIL: sem_post never blocks
        self._sem = ctypes.create_string_buffer(64)                 # >= sizeof(sem_t) on every glibc ABI
        if self._libc.sem_init(self._sem, 0, 0) != 0:
            raise OSError(ctypes.get_errno(), "sem_init failed")
        _KEEPALIVE.append(self._sem)
        self.sem_ptr = ctypes.addressof(self._sem)
        self.post_fn = ctypes.cast(self._libc.sem_post, ctypes.c_void_p).value
        self._libc.sem_timedwait.argtypes = [ctypes.c_void_p, ctypes.POINTER(_Timespec)]
        self._libc.sem_trywait.argtypes = [ctypes.c_void_p]
        self._libc_gil.sem_post.argtypes = [ctypes.c_void_p]
        self.rings = 0
        self.wakeups = 0

    def ring(self) -> None:
        self.rings += 1
        self._libc_gil.sem_post(self.sem_ptr)

    def wait(self, timeout_s: Optional[float]) -> bool:
        """Block (GIL released) until rung or ``timeout_s``; then drain the count.  ``True`` if rung."""
        t = time.time() + (3600.0 if timeout_s is None else max(0.0, timeout_s))
        ts = _Timespec(int(t), int((t - int(t)) * 1e9))
        rung = self._libc.sem_timedwait(self.sem_ptr, ctypes.byref(ts)) == 0
        while self._libc.sem_trywait(self.sem_ptr) == 0:
            rung = True
        self.wakeups += 1
        return rung


class PyDoorbell:
    """Portable fallback: an event flag (no device callback; the sink then waits with a bounded timeout)."""

    native = False
    post_fn = 0
    sem_ptr = 0

    def __init__(self) -> None:
        self._ev = threading.Event()
        self.rings = 0
        self.wakeups = 0

    def ring(self) -> None:
        self.rings += 1
        self._ev.set()

    def wait(self, timeout_s: Optional[float]) -> bool:
        rung = self._ev.wait(timeout_s)
        self._ev.clear()
        self.wakeups += 1
        return rung


def make_doorbell(native: bool = True) -> Any:
    if native and sys.platform.startswith("linux"):
        try:
            return HostDoorbell()
        except (OSError, AttributeError):
            pass
    return PyDoorbell()
