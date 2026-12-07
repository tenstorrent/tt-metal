# SPDX-FileCopyrightText: © 2026 Tenstorrent AI ULC
#
# SPDX-License-Identifier: Apache-2.0
"""HS.3 (IDS_READ_ASYNC=on): a chunk's ids read back from the engine input without a wait on the main thread.

The serving entries need the chunk's host ids only for the engram host step (the slots' id history, the engram tails,
the n-gram hash and the table lookup); nothing on the device needs them (the embedding reads the engine input). The
main thread enqueues the reads of mesh column 0's rows and a mesh event behind them on CQ 0 (``PendingIds``), makes
the un-shuffle map (``src``: natural row d -> its flat index in the reads; a host table of the chunk header, made as
the old path made the ids) and goes on with the setup and layer 0's launches. The model's begin then starts ONE C++
chain (``start``: tt/engram_host_cpp.start_chain): the chain thread waits for the event (ttnn.bringup.ds41.mesh_event_wait_handle,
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
    def __init__(
        self, mesh, inp, src: torch.Tensor | None, pad: int, w: int, sp_axis: int = 0, tp_axis: int = 1, chunk=None
    ):
        """``inp``: the engine input (uint32 [SP, 1, >= w] a mesh row, replicated over TP); ``src`` [chunk] int64:
        natural row d's flat index r w + j in column 0's reads (row r's first ``w`` ids), -1 for ``pad``. HS.4
        (HOST_SETUP_CPP=on): None with ``chunk``: the map is made by ``start_setup``'s C++ call (an empty buffer)."""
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
        self.w, self.pad, self._sp = int(w), int(pad), sp
        self.src_ready = src is not None  # (HS.4: False until start_setup's C++ call wrote the map)
        if src is None:  # HS.4: written by start_setup (tt/csrc/engram_host.cpp chunk_setup) before the chain reads it
            self.src = torch.empty(int(chunk), dtype=torch.int64)
        else:
            self.src = src.contiguous()
            assert self.src.dtype == torch.int64 and int(self.src.max()) < sp * w, (self.src.dtype, sp, w)
        self.nat = torch.empty(self.src.numel(), dtype=torch.int64)
        self._wait = ttnn.bringup.ds41.mesh_event_wait_handle(self._ev)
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
            assert self.src_ready, "HS.4: a PendingIds without its map runs through start_setup only"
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

    def start_setup(self, src_geo, items, carry, n_layers, hasher, layer, job=None, threads=None, keep=()):
        """HS.4 (HOST_SETUP_CPP=on), main thread: the chunk's host setup and the chain in one C++ call
        (tt/engram_host_cpp.setup_chain; ``src_geo`` (0, start, valid) single / (1, 0, 0) packed) -> the tails
        [2, n_layers, n_items, tail_len] (before; the ones the chain writes)."""
        from .engram_host_cpp import setup_chain

        with self._lock:
            assert self._chain is None, "the chain of these ids runs already"
            assert not self.src_ready, "HS.4: start_setup writes the map itself (a PendingIds made without src)"
            kind, a, b = src_geo
            keep = list(keep) + [self._hs, self._ev, self._bufs]
            self._chain, tails = setup_chain(
                self._wait,
                self.rows,
                self.w,
                self.src,
                self.nat,
                self.pad,
                (int(kind), int(self._sp) if kind == 0 else 0, int(a), int(b)),
                items,
                carry,
                n_layers,
                hasher,
                layer,
                job,
                threads,
                keep,
            )
            self.src_ready = True
        return tails

    def wait(self) -> dict:
        """The chain's times (waits for it; the GIL released once)."""
        if self._chain is None:
            self.start()
        return self._chain.wait()

    def get(self) -> torch.Tensor:
        """The chunk's natural-order ids [chunk] int64 (waits for the chain)."""
        self.wait()
        return self.nat


def host_setup_on() -> bool:
    """HS.4 HOST_SETUP_CPP=on (call-time): the serving chunk's host setup in one C++ call (tt/model._setup_plan)."""
    from .settings import settings

    return settings.get("HOST_SETUP_CPP") == "on"


def resolve(tokens):
    """Host ids from a tensor or a PendingIds (waits)."""
    return tokens.get() if isinstance(tokens, PendingIds) else tokens
