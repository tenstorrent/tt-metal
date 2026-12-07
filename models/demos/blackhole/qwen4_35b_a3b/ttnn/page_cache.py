# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Drop-behind for the converter weight files (``QWEN4_DROP_WEIGHT_CACHE=1``, default OFF; host only, stdlib only).

Every model build streams ~70 GB of ``chip<k>.tensorbin`` files through the page cache; with the 41 GB PLE table that exceeds the 68 GB cache, so a build evicts the table (residency
0.97 -> 0.47 at a cell boundary, the feed window of 2026-12-06) and the decode loop then takes page faults in the PLE gather.  With the flag on, the files a build has read are dropped from the
cache again (``posix_fadvise(DONTNEED)``, no root, clean pages), so the weights never accumulate and the table stays resident across builds.

``ttnn.load_tensor`` MMAPS the file and reads it lazily, at ``to_device`` / ``to_torch``: DONTNEED on a still-mapped page is a no-op (measured: residency 1.0 -> 1.0 while the host tensor is alive,
1.0 -> 0.0 once it is freed).  So ``Unit.host`` only ``note``s the path, and the model build calls ``drop_noted`` where the host tensors are gone: after every layer and at the end of the build.
A file that is still mapped then simply keeps its pages (never a correctness issue).  The PLE table lives in the checkpoint safetensors, never in these files.
"""
from __future__ import annotations

import os
import threading

ENV = "QWEN4_DROP_WEIGHT_CACHE"
stats = {"files": 0, "bytes": 0, "errors": 0}  # cumulative over the process (the build logs it)
_lock = threading.Lock()
_noted: dict[str, None] = {}  # insertion-ordered set of the paths read since the last drop


def enabled() -> bool:
    return os.environ.get(ENV, "0") == "1"


def note(path) -> None:
    """Remember a converter file a host tensor was loaded from (no-op with the flag off)."""
    if enabled():
        with _lock:
            _noted[os.fspath(path)] = None


def drop_noted() -> dict:
    """DONTNEED every noted file once and forget it; returns ``{"files", "bytes", "errors"}`` of this call (an OSError is counted, never raised: the drop is an optimisation)."""
    with _lock:
        paths = list(_noted)
        _noted.clear()
    out = {"files": 0, "bytes": 0, "errors": 0}
    for p in paths:
        try:
            fd = os.open(p, os.O_RDONLY | getattr(os, "O_CLOEXEC", 0))
            try:
                size = os.fstat(fd).st_size
                os.posix_fadvise(fd, 0, 0, os.POSIX_FADV_DONTNEED)
            finally:
                os.close(fd)
            out["files"] += 1
            out["bytes"] += size
        except OSError:
            out["errors"] += 1
    for k, v in out.items():
        stats[k] += v
    return out
