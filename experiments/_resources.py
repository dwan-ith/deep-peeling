"""Memory guard shared by the experiment runners.

Other programs on the machine change how much memory is free.  An experiment
that dies with an out-of-memory error says nothing about the method, so
runners wait for headroom before each job, retry once after an OOM, and label
anything still failing as a *resource failure* (never as a method result).
"""

from __future__ import annotations

import ctypes
import sys
import time

OOM_MARKERS = ("MemoryError", "bad_alloc", "Unable to allocate", "SystemError: <built-in function compile>")


def free_commit_gb() -> float:
    """Free commit memory (RAM + page file) in GB; large if unknown."""
    if sys.platform != "win32":
        try:
            import os

            return os.sysconf("SC_AVPHYS_PAGES") * os.sysconf("SC_PAGE_SIZE") / 2 ** 30
        except (ValueError, OSError, AttributeError):
            return 1e9

    class MEMORYSTATUSEX(ctypes.Structure):
        _fields_ = [("dwLength", ctypes.c_ulong), ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong), ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong), ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong), ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong)]

    st = MEMORYSTATUSEX()
    st.dwLength = ctypes.sizeof(MEMORYSTATUSEX)
    ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(st))
    return st.ullAvailPageFile / 2 ** 30


def wait_for_memory(min_gb: float = 3.0, max_wait_s: int = 3600, log=print) -> bool:
    """Block until at least ``min_gb`` is free (or the wait times out)."""
    t0 = time.time()
    warned = False
    while free_commit_gb() < min_gb:
        if not warned:
            log(f"[resources] waiting: {free_commit_gb():.1f} GB free, need {min_gb} GB")
            warned = True
        if time.time() - t0 > max_wait_s:
            return False
        time.sleep(30)
    return True


def is_oom(text: str) -> bool:
    return any(m in (text or "") for m in OOM_MARKERS)
