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
* ``Steady.mark(what, key)`` at the end of every request (``Sp4Ops.finish_request``, key = (lane, n)): the DRAM bytes per bank must not grow from one request to the next unless a capture happened in
  between (a new trace variant allocates its outputs).  It catches the allocation sites nobody listed.  D-341 (SP4_N_PROGRAMS): the kernel binaries of the programs a NEW prompt length builds (the slice /
  QSA / mask programs are shaped by the exact n, ~57 programs, ~100 KB per bank) are DRAM allocations too, by design unbounded in n, so growth at the FIRST use of a (lane, n) is a WARNING with the bytes
  (``FIRST_USE``), and only growth when that (lane, n) was already seen (a repeat must allocate nothing: a tensor leak) is a ``late`` ERROR that raises under STRICT=1.  ``key=None`` (any other caller)
  keeps the old rule: it raises only with STRICT=1 AND ``QWEN4_PERSIST_BYTES_RAISE=1``.
  S4 cell A (TIS server): the first-use WARNING goes through its own logger ``qwen4.sp4_first_use``, NOT ``qwen4.persist_guard``.  A server whose root logger prints ``%(name)s`` (the TIS run_vllm_api_server.py does:
  utils.prompt_client's basicConfig) put the substring ``persist_guard`` into every first-use line and tripped the windows' ``persist_guard`` gate string (S3 / vision windows print the bare message: no match);
  the gate string stays what D-341 pre-registered: only the ERRORs of ``late`` (message ``persistent device allocation AFTER a decode trace``, stack with this file's name) match.
"""

from __future__ import annotations

import logging
import os
import traceback

LOG = logging.getLogger("qwen4.persist_guard")
FIRST_USE_LOG = logging.getLogger(
    "qwen4.sp4_first_use"
)  # the first-use growth WARNING: a name WITHOUT the gate string (see the module docstring)
STRICT_ENV = "QWEN4_PREFILL_STRICT"
BYTES_RAISE_ENV = "QWEN4_PERSIST_BYTES_RAISE"
CHUNKED_ENV = "QWEN4_SPEC_CHUNKED_PREFILL"  # 1: interleaved chunked prefill: a chunk shape first run since the previous mark excuses the growth (``Steady.note_chunk``)
TRACE_ENV = "QWEN4_PERSIST_TRACE"  # 1: print the DRAM bytes per bank and the delta at every step of an SP4 request (attribution of a byte-net hit; diagnostic only)
LATE: list = []  # (what, key) of every late allocation seen by this process
FIRST_USE: list = (
    []
)  # ((lane, n), bytes per bank) of every growth at the first use of a (lane, n): the cost of a new prompt length, not a violation
POOLED = [
    False
]  # D-628: the carries of an SP4 request are allocated once, before the first capture (``Sp4Backend`` pool): a replay between the chunks of a request is safe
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
    if ACTIVE[0] and not POOLED[0]:
        late(
            "decode trace replay while an SP4 request is in flight (its carries are persistent, allocated after the captures)",
            ACTIVE[0],
        )


def dram_bytes(mesh) -> int:
    import ttnn

    return ttnn.get_memory_view(mesh, ttnn.BufferType.DRAM).total_bytes_allocated_per_bank


def l1_small_bytes(mesh) -> int:
    """D-343 (SP4_L1SMALL): the L1_SMALL region (4096 B / bank) fills by 256 B per NEW padded width (the global semaphores of the width-shaped all_gathers); window 5 died of it at n = 1025."""
    import ttnn

    return ttnn.get_memory_view(mesh, ttnn.BufferType.L1_SMALL).total_bytes_allocated_per_bank


_trace_last: list = [None]
_trace_l1_last: list = [None]


def trace(what: str, io) -> None:
    """``QWEN4_PERSIST_TRACE=1``: one ``persist_trace`` line per call with the DRAM bytes per bank and the delta since the previous call (any step, any request), then the L1_SMALL bytes per bank and its delta."""
    if os.environ.get(TRACE_ENV) != "1":
        return
    b, last = dram_bytes(io.mesh), _trace_last[0]
    _trace_last[0] = b
    l1, l1_last = l1_small_bytes(io.mesh), _trace_l1_last[0]
    _trace_l1_last[0] = l1
    print(
        f"persist_trace {what} bytes_per_bank={b} delta={0 if last is None else b - last:+d} l1_small={l1} l1_small_delta={0 if l1_last is None else l1 - l1_last:+d}",
        flush=True,
    )


class Steady:
    """``mark`` at the same point of every request: from the second call after a capture on, compares the DRAM bytes per bank with the previous mark.  ``probe()`` -> (bytes, captures) or None before any capture."""

    def __init__(self, probe):
        self.probe, self.prev, self.seen = probe, None, set()
        self.chunks, self.new_chunk = set(), False

    def note_chunk(self, geom) -> None:
        """eval22 (D-811): under ``QWEN4_SPEC_CHUNKED_PREFILL=1`` chunks of several requests interleave, so the DRAM growth since the previous mark may come from a chunk of ANOTHER in-flight request that
        ran a (start, end) shape for the first time (its program binaries); the request finishing next would be billed for it and a repeat (lane, n) flagged as a leak.  Called by ``Sp4Ops.end_chunk``.
        """
        if os.environ.get(CHUNKED_ENV) == "1" and geom not in self.chunks:
            self.chunks.add(geom)
            self.new_chunk = True

    def mark(self, what: str, key=None) -> None:
        cur = self.probe()
        prev, self.prev = self.prev, cur
        new_chunk, self.new_chunk = self.new_chunk, False
        if cur and prev and cur[1] == prev[1] and cur[0] > prev[0]:
            msg = f"{what}: +{cur[0] - prev[0]} B per bank since the previous request, no capture in between"
            if key is not None and (
                key not in self.seen or new_chunk
            ):  # first use of this (lane, n): the binaries of its new programs
                FIRST_USE.append((key, cur[0] - prev[0]))
                FIRST_USE_LOG.warning(
                    "DRAM growth at the first use of %r (kernel binaries of new programs, SP4_N_PROGRAMS): %s", key, msg
                )
            elif key is not None:  # a repeat of a seen (lane, n) grew: nothing of it may be new
                late(
                    "DRAM growth", f"{msg}; (lane, n) {key!r} was already seen: a leak", fatal=None
                )  # fatal=None: STRICT=1 raises
            else:
                late(
                    "DRAM growth",
                    msg,
                    fatal=os.environ.get(STRICT_ENV) == "1" and os.environ.get(BYTES_RAISE_ENV) == "1",
                )
        if cur and key is not None:
            self.seen.add(key)
