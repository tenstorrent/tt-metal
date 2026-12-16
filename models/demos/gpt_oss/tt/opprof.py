# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""(diagnosis, DFLASH_OPPROF=1) per-op device time of resumed prefills: every ttnn op called while ACTIVE is
synchronized before and after (outermost calls only); totals per (op, caller file:line). Logged every N prefills."""
import os
import sys
import time

import ttnn

ACTIVE = False
_sync = ttnn.synchronize_device  # captured before install() wraps anything
_SKIP = {"synchronize_device", "get_device_tensors", "from_torch", "to_torch", "from_device", "to_device"}
_depth = 0
_mesh = None
ACC = {}  # (bucket, op, site) -> [calls, ms]
_tot = {}  # bucket -> [prefills, ms]
_n = 0
EVERY = int(os.environ.get("DFLASH_OPPROF_EVERY", "40"))
_installed = False


def install():
    """Patch FastOperation.__call__ once (class level: no module attribute is replaced)."""
    global _installed
    if _installed:
        return
    _installed = True
    from ttnn.decorators import FastOperation

    orig = FastOperation.__call__

    def call(self, *a, **k):
        global _depth
        if not ACTIVE or _depth:
            return orig(self, *a, **k)
        f = sys._getframe(1)
        site = f"{os.path.basename(f.f_code.co_filename)}:{f.f_lineno}"
        _sync(_mesh)
        t0 = time.perf_counter()
        _depth += 1
        try:
            return orig(self, *a, **k)
        finally:
            _depth -= 1
            _sync(_mesh)
            name = getattr(self, "python_fully_qualified_name", "?").replace("ttnn.", "")
            e = ACC.setdefault((BUCKET, name, site), [0, 0.0])
            e[0] += 1
            e[1] += (time.perf_counter() - t0) * 1e3

    FastOperation.__call__ = call


BUCKET = 0


def start(mesh, seq):
    global ACTIVE, _mesh, BUCKET
    install()
    _mesh = mesh
    BUCKET = seq
    _sync(mesh)
    ACTIVE = True
    return time.perf_counter()


def stop(t0):
    global ACTIVE, _n
    _sync(_mesh)
    ACTIVE = False
    t = _tot.setdefault(BUCKET, [0, 0.0])
    t[0] += 1
    t[1] += (time.perf_counter() - t0) * 1e3
    _n += 1
    if _n % EVERY == 0:
        from loguru import logger

        for b, (np_, ms) in sorted(_tot.items()):
            rows = sorted(((v[1], v[0], op, site) for (bb, op, site), v in ACC.items() if bb == b), reverse=True)
            acc = sum(r[0] for r in rows)
            logger.info(f"DFLASH_OPPROF seq {b}: {np_} prefills, {ms / np_:.1f} ms each, ops {acc / np_:.1f} ms")
            for ms_, c, op, site in rows[:40]:
                logger.info(f"DFLASH_OPPROF seq {b}   {ms_ / np_:7.2f} ms {c / np_:6.1f}x {op} @ {site}")
