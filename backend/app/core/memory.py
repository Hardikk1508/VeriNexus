"""Keep the process small on Render's free tier (512 MB), and report its size.

On Linux, glibc gives each thread that allocates its own malloc arena (up to 8
per core), and memory freed inside an arena is rarely returned to the system.
With the worker threads here that inflates the process for no gain. On other
systems these calls do nothing.
"""

import ctypes
import logging
import resource
import sys
from typing import Dict, Optional

log = logging.getLogger("verinexus.memory")

_M_ARENA_MAX = -8  # glibc mallopt option, the same knob as MALLOC_ARENA_MAX


def _libc() -> Optional[ctypes.CDLL]:
    if not sys.platform.startswith("linux"):
        return None
    try:
        return ctypes.CDLL("libc.so.6")
    except OSError:
        return None


_LIBC = _libc()


def limit_malloc_arenas(n: int = 2) -> None:
    """Call before threads start allocating; arenas already created stay."""
    if _LIBC is not None and hasattr(_LIBC, "mallopt"):
        _LIBC.mallopt(_M_ARENA_MAX, n)


def release() -> None:
    """Hand freed heap memory back to the system, e.g. after a research run."""
    if _LIBC is not None and hasattr(_LIBC, "malloc_trim"):
        try:
            _LIBC.malloc_trim(0)
        except Exception:  # noqa: BLE001
            log.debug("malloc_trim failed", exc_info=True)


def usage_mb() -> Dict[str, object]:
    """This process's memory now and at its peak; on Linux, also the container's
    usage, peak and limit (what Render's out-of-memory kill goes by)."""
    out: Dict[str, object] = {}
    try:
        with open("/proc/self/status") as fh:
            for line in fh:
                if line.startswith("VmRSS:"):
                    out["process"] = round(int(line.split()[1]) / 1024)
                elif line.startswith("VmHWM:"):
                    out["process_peak"] = round(int(line.split()[1]) / 1024)
    except OSError:
        peak = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
        out["process_peak"] = round(peak / (1 << 20 if sys.platform == "darwin" else 1 << 10))
    for name, key in (
        ("memory.current", "container"),
        ("memory.peak", "container_peak"),
        ("memory.max", "container_limit"),
    ):
        try:
            with open(f"/sys/fs/cgroup/{name}") as fh:
                raw = fh.read().strip()
            out[key] = raw if raw == "max" else round(int(raw) / (1 << 20))
        except (OSError, ValueError):
            pass
    return out
