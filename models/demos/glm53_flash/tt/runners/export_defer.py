# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""Deferred export finish for the GLM-5.3 Flash prefill runner (``GLM53F_EXPORT_DEFER=1``, default off).

Where a full chunk's time goes on host 30 (live runner log, 2026-11-30, 163 + 19 full 12,288-token chunks, medians):
CHUNK_START -> prefill timer 0.017 s, ``model.prefill`` host dispatch 1.13 s (the device runs behind it), export
0.52 s (DSA rows read through the command queue -- the first read also waits for the device to finish the chunk --,
pack + raw slab writes, the host-store capture, KDA slab copies + sync), log 0.018 s; the next chunk is already in the
H2D socket (1 ms to its CHUNK_START). Nothing of the export overlaps the next chunk's compute.

The device must finish a chunk before its rows can be read (one command queue), and the KDA carries must be copied to
the slabs before the next chunk mutates them, so both stay where they are. What does not need the device -- packing
the rows, the raw writes into the export slabs (UMD, not the command queue), the host-store put and the chunk's layer
acks -- can wait until the NEXT chunk has been dispatched, and then runs on the main thread while the device computes
that chunk (single-threaded: no worker, no GIL contention with the dispatch, unlike ``GLM53F_EXPORT_ASYNC=pack``,
tt-blaze G53F-0309, whose worker slowed the dispatch by ~0.05 s per chunk for a net -1.1 %).

Holding a chunk's acks is only safe while the engine is going to send another chunk: it sends nothing more for a
burst until it holds that burst's acks (the G53F-0309 hang). So:

* only a chunk whose header is MARKED and not the last (tt-d-gen ``mark_last_chunk``: bit 29 set, bit 30 clear) and is
  full is held; a last, unmarked, ragged, empty or skipped chunk finishes at once, as today;
* at most one chunk is held, and anything that is not the held chunk's computed continuation runs it first, so acks
  stay in chunk order (``before_chunk``);
* just before the runner blocks on the H2D socket, ``before_socket_wait`` looks at the socket (the G53F-0309 probe:
  data-ready semaphore + the waiting transfer's 12-byte header, read raw over the NOC): the held chunk stays held only
  when the waiting transfer is its continuation; nothing waiting, a sentinel, any other chunk, or no / a failing probe
  -> it runs first. An aborted burst (no next chunk) therefore drains before the wait, never hangs.

Pure Python (no ttnn import): the policy is unit-tested on the host, ``tests/test_export_defer.py``.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Optional, Sequence

# probe() -> None when no transfer is waiting in the socket, else the waiting transfer's header words (slot, start, end)
Probe = Callable[[], Optional[Sequence[int]]]


@dataclass
class Held:
    finish: Callable[[], None]
    start: int
    end: int
    request_id: int


def may_hold(last: Optional[bool], start: int, end: int, chunk: int) -> bool:
    """Only a full chunk whose marked header says it is not the burst's last may wait for the next chunk's dispatch."""
    return last is False and end - start == chunk


class DeferredExport:
    def __init__(self, probe: Optional[Probe] = None, *, log: Optional[Callable[[str], None]] = None):
        self.probe = probe
        self.log = log or (lambda msg: None)
        self.held: Optional[Held] = None
        self.probe_error: Optional[str] = None
        # counters (logged by the runtime): finishes run behind the next chunk's dispatch, run in order before another
        # kind of chunk, drained before a socket wait, and kept across a socket wait
        self.overlapped = 0
        self.in_order = 0
        self.drained = 0
        self.kept = 0

    # ------------------------------------------------------------------ the three call sites
    def hold(self, finish: Callable[[], None], start: int, end: int, request_id: int) -> None:
        assert self.held is None, f"a held chunk [{self.held.start}, {self.held.end}) was not finished"
        self.held = Held(finish, int(start), int(end), int(request_id))

    def before_chunk(self, start: int, computed: bool) -> None:
        """At the top of the runtime's chunk: anything but the held chunk's computed continuation finishes it first."""
        if self.held is not None and not (computed and int(start) == self.held.end):
            self.run("in order")

    def after_dispatch(self) -> bool:
        """After the continuation's compute has been dispatched: finish the held chunk while the device runs it."""
        return self.run("overlap")

    def before_socket_wait(self) -> str:
        """``"idle"`` (nothing held), ``"kept"`` (the held chunk's continuation is already in the socket) or
        ``"drained"`` (the held chunk finished first)."""
        if self.held is None:
            return "idle"
        head = self._peek()
        if head is not None and len(head) >= 3:
            word, start, end = (int(w) for w in head[:3])
            if word >= 0 and start == self.held.end and end > start:
                self.kept += 1
                return "kept"
        self.run("drained")
        return "drained"

    # ------------------------------------------------------------------ internals
    def run(self, why: str) -> bool:
        h, self.held = self.held, None
        if h is None:
            return False
        if why == "overlap":
            self.overlapped += 1
        elif why == "drained":
            self.drained += 1
        else:
            self.in_order += 1
        h.finish()
        return True

    def _peek(self) -> Optional[Sequence[int]]:
        if self.probe is None:
            return None
        try:
            return self.probe()
        except Exception as e:  # noqa: BLE001 -- a failed probe degrades to drain-always, never to a hang
            self.probe_error = f"{type(e).__name__}: {e}"
            self.log(f"[glm53f-export] defer: socket probe failed ({self.probe_error}); draining before every wait")
            self.probe = None
            return None

    def summary(self) -> str:
        return f"overlapped {self.overlapped}, in order {self.in_order}, drained {self.drained}, kept {self.kept}" + (
            "" if self.probe is not None else " (no probe: drain-always)"
        )


__all__ = ["DeferredExport", "Held", "Probe", "may_hold"]
