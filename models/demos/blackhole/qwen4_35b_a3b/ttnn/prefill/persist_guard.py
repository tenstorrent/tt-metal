# SPDX-FileCopyrightText: Copyright (c) 2026 Tenstorrent AI ULC
# SPDX-License-Identifier: Apache-2.0
"""Tripwire: a PERSISTENT device allocation made after the first decode trace was captured.

A tensor allocated after ``ttnn.begin_trace_capture`` can land on an address the trace uses for an intermediate; every replay then overwrites it.  The SP4 prefill kept lazily created constants
(``MeshIO._const`` owner flags) that were first used after the captures: a replay window changed the pair-1 owner flag and every pair-1 user (B=4 lanes 2-3 ...) was prefilled with a wrong state
(sp4-det cell d1).  Two nets, both loud (one ERROR log line with the key and the stack):

* ``late(what, key)`` at every creation site of a lazily created persistent tensor (``MeshIO._const``): ``QWEN4_PREFILL_STRICT=1`` raises.
* ``replay()`` at every decode trace replay: the carries of an SP4 request (GDN state / history, PLE state) are allocated per request, so after the first capture, and live across its chunks; a replay while one is
  alive can overwrite them.  ``request_begin`` / ``request_end`` bracket a request (``Sp4Ops``); the current ``prefill_batch`` never replays inside one, a server that interleaves decode between the chunks
  of a long prompt must not allocate the carries after the captures (pool them before) -> this is loud then.  Raises under STRICT like ``late``.
* ``Steady.mark(what)`` at the end of every request (``Sp4Ops.finish_request``): the DRAM bytes per bank must not grow from one request to the next unless a capture happened in between (a new trace
  variant allocates its outputs).  It catches the allocation sites nobody listed.  It raises only with STRICT=1 AND ``QWEN4_PERSIST_BYTES_RAISE=1``: the byte count has not been checked against chips
  for one-shot growth (``R_head`` / candidate tensors re-pointed by the first request), so the first windows log it and the sp4-det verdict carries ``persist_late``.
"""

from __future__ import annotations

import logging
import os
import traceback

LOG = logging.getLogger("qwen4.persist_guard")
STRICT_ENV = "QWEN4_PREFILL_STRICT"
BYTES_RAISE_ENV = "QWEN4_PERSIST_BYTES_RAISE"
TRACE_ENV = "QWEN4_PERSIST_TRACE"  # 1: print the DRAM bytes per bank and the delta at every step of an SP4 request (attribution of a byte-net hit; diagnostic only)
LATE: list = []  # (what, key) of every late allocation seen by this process
ACTIVE = [0]  # 1 between an SP4 request's begin and its finish / abort (one prefill at a time): its carries are alive


def late(what: str, key=None, *, fatal: bool | None = None) -> None:
    """Record + log one late allocation; raise when ``fatal`` (default: ``QWEN4_PREFILL_STRICT=1``)."""
    msg = (
        f"*** persistent device allocation AFTER a decode trace was captured: {what} {key!r}; "
        "it can alias a trace intermediate and be overwritten by every replay (wrong prefill state) ***"
    )
    LATE.append((what, key))
    LOG.error("%s\n%s", msg, "".join(traceback.format_stack(limit=10)[:-1]))
    if os.environ.get(STRICT_ENV) == "1" if fatal is None else fatal:
        raise RuntimeError(msg)


def request_begin() -> None:
    ACTIVE[0] = 1


def request_end() -> None:
    ACTIVE[0] = 0


def replay() -> None:
    """Called by ``TraceDriver.replay``: a decode replay while an SP4 request's carries are alive is a late-allocation hazard."""
    if ACTIVE[0]:
        late(
            "decode trace replay while an SP4 request is in flight (its carries are persistent, allocated after the captures)",
            ACTIVE[0],
        )


def dram_bytes(mesh) -> int:
    import ttnn

    return ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank


_trace_last: list = [None]


def trace(what: str, io) -> None:
    """``QWEN4_PERSIST_TRACE=1``: one ``persist_trace`` line per call with the DRAM bytes per bank and the delta since the previous call (any step, any request)."""
    if os.environ.get(TRACE_ENV) != "1":
        return
    b, last = dram_bytes(io.mesh), _trace_last[0]
    _trace_last[0] = b
    print(f"persist_trace {what} bytes_per_bank={b} delta={0 if last is None else b - last:+d}", flush=True)


class Steady:
    """``mark`` at the same point of every request: from the second call after a capture on, compares the DRAM bytes per bank with the previous mark.  ``probe()`` -> (bytes, captures) or None before any capture."""

    def __init__(self, probe):
        self.probe, self.prev = probe, None

    def mark(self, what: str) -> None:
        cur = self.probe()
        prev, self.prev = self.prev, cur
        if cur and prev and cur[1] == prev[1] and cur[0] > prev[0]:
            fatal = os.environ.get(STRICT_ENV) == "1" and os.environ.get(BYTES_RAISE_ENV) == "1"
            late(
                "DRAM growth",
                f"{what}: +{cur[0] - prev[0]} B per bank since the previous request, no capture in between",
                fatal=fatal,
            )
