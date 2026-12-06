# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.3 (IDS_READ_ASYNC=on): a chunk's ids read back from the engine input without a wait on the main thread.

The serving entries need the chunk's host ids only for the engram host step (the slots' id history, the engram tails,
the n-gram hash and the table lookup); nothing on the device needs them (the embedding reads the engine input). The
main thread enqueues the reads of mesh column 0's rows and a mesh event behind them on CQ 0 (``PendingIds``), makes
the un-shuffle map (``src``: natural row d -> its flat index in the reads; a host table of the chunk header, made as
the old path made the ids) and goes on with the setup and layer 0's launches. The model's begin then starts ONE C++
chain (``start``: tt/engram_host_cpp.start_chain): the chain thread waits for the event (ttnn mesh_event_wait_handle,
no GIL), writes the natural-order ids into ``nat``, the slots' id history and every engram layer's new tail, and
hashes + tiles the first engram layer's rows; no Python runs between the read's completion and the staged rows
(DS41-511). ``get()`` (any thread) waits for the chain and returns ``nat``; a PendingIds nobody started is started
then with no engram work (a path that needs the host ids on the main thread)."""

from __future__ import annotations

import threading

import numpy as np
import torch

import ttnn


class PendingIds:
    def __init__(self, mesh, inp, src: torch.Tensor, pad: int, w: int, sp_axis: int = 0, tp_axis: int = 1):
        """``inp``: the engine input (uint32 [SP, 1, >= w] a mesh row, replicated over TP); ``src`` [chunk] int64:
        natural row d's flat index r w + j in column 0's reads (row r's first ``w`` ids), -1 for ``pad``."""
        assert sp_axis == 0 and tp_axis == 1, (sp_axis, tp_axis)
        sp, tp = int(mesh.shape[sp_axis]), int(mesh.shape[tp_axis])
        dev = ttnn.get_device_tensors(inp)
        # (column 0's rows: device r * tp in row-major order, as _host_ids / packed_device.ids_from_input read them)
        self._hs = [ttnn.from_device(dev[r * tp], blocking=False) for r in range(sp)]
        rng = ttnn.MeshCoordinateRange(ttnn.MeshCoordinate(0, 0), ttnn.MeshCoordinate(sp - 1, 0))
        self._ev = ttnn.record_event(mesh, 0, device_range=rng)
        # (each read's host buffer, allocated before the read was enqueued: its address now, its bytes after the event)
        self._bufs = [
            torch.from_dlpack(h.host_buffer().get_shard(ttnn.MeshCoordinate(r, 0))) for r, h in enumerate(self._hs)
        ]
        for b in self._bufs:
            assert b.is_contiguous() and b.numel() * b.element_size() >= 4 * w, (b.shape, b.dtype, w)
        self.rows = np.array([b.data_ptr() for b in self._bufs], dtype=np.uint64)
        self.w, self.pad = int(w), int(pad)
        self.src = src.contiguous()
        assert self.src.dtype == torch.int64 and int(self.src.max()) < sp * w, (self.src.dtype, sp, w)
        self.nat = torch.empty(self.src.numel(), dtype=torch.int64)
        self._wait = ttnn._ttnn.events.mesh_event_wait_handle(self._ev)
        self._chain = None
        self._lock = threading.Lock()

    def __del__(self):
        # (never started: the reads may still be landing in our host buffers; wait for them before they are freed)
        if getattr(self, "_chain", 1) is None and getattr(self, "_ev", None) is not None:
            ttnn.event_synchronize(self._ev)

    def numel(self) -> int:
        return int(self.nat.numel())

    def start(self, hist=(), tails=(), hasher=None, layer=None, job=None, threads=None, keep=()) -> None:
        """Main thread: start the chain (once; tt/engram_host_cpp.start_chain's arguments after ``nat``)."""
        from .engram_host_cpp import start_chain

        with self._lock:
            assert self._chain is None, "the chain of these ids runs already"
            assert hasher is not None or not (tails or job), "tails / a layer job need the hasher"
            keep = list(keep) + [self._hs, self._ev, self._bufs]
            self._chain = start_chain(
                self._wait,
                self.rows,
                self.w,
                self.src,
                self.nat,
                self.pad,
                list(hist),
                list(tails),
                hasher,
                layer,
                job,
                threads,
                keep,
            )

    def wait(self) -> dict:
        """The chain's times (waits for it; the GIL released once)."""
        if self._chain is None:
            self.start()
        return self._chain.wait()

    def get(self) -> torch.Tensor:
        """The chunk's natural-order ids [chunk] int64 (waits for the chain)."""
        self.wait()
        return self.nat


def resolve(tokens):
    """Host ids from a tensor or a PendingIds (waits)."""
    return tokens.get() if isinstance(tokens, PendingIds) else tokens
