"""Streamed taps for the DFlash 2 drafter: the trainer's end of the tap transport (``dflash_taps``).

``TapIngest`` creates the shared-memory ring (``dflash_taps.shm_ring.ShmTapRing``) that the receiver sidecar
(``python -m dflash_taps.receiver``) fills straight from MPI: one micro-batch of tap-major taps
``[N, num_taps, C, target_hidden]`` (bf16 bits) per slot, plus its tokens and metadata.

A background thread scatters each published micro-batch, in order, into one contiguous chunk per device
(``dflash_taps.layout.ShardScatter``: device ``(r, d)`` gets sequences ``[r N/dp, (r+1) N/dp)`` and columns
``[d h, (d+1) h)`` of every tap, ``h = target_hidden / tp``) in one of two staging buffers, and frees the ring slot.
That is host-only work, overlapped with the previous step's device work. ``next_batch`` (main thread) uploads the
chunks with ``ttml.core.distributed.borrowed_shards_to_device``: each chunk is wrapped as a borrowed host tensor (no
copy) and copied to its device, then the device is synchronized so the staging buffer can be refilled. The batch is
built with ``make_batch(..., taps_device=...)``.

``upload="overlap"`` takes the upload off the step's critical path. It needs the device opened with a second command
queue (``ttml.open_device_mesh(..., num_command_queues=command_queues())`` with ``TTML_NUM_COMMAND_QUEUES=2``; ttml ops
run on CQ0). The training loop calls ``prefetch()`` after enqueuing a
micro-batch's forward and backward, before anything synchronizes: the next micro-batch is copied on CQ1
(``ttnn.copy_host_to_device_tensor``) into one of two persistent device buffers while CQ0 computes. Events order it:
the CQ1 write of a buffer waits for the CQ0 work of the micro-batch that last read it, and CQ0 waits for the write
before the next micro-batch uses it. The bytes and the layout are the same as ``upload="borrowed"``.

With ``layout="device"`` the receiver lands every tap's TP column segments straight in the per-device layout (the
forwarders cut them on the prefill hosts; ``dflash_taps.transport``), so there is no scatter and no staging buffer: the
upload reads the ring slot itself, and the slot goes back to the receiver once the upload has read it. The receiver's
heartbeat in the ring (``stall_s``) turns a dead or hung sidecar into an error within ``stall_s``.

``upload="from_torch"`` instead builds the host tensor on the background thread with ``ttnn.from_torch`` per chunk
(a host copy) and ``ttnn.from_host_shards``, then ``ttnn.to_device``: the slower path, kept for comparison.

Requires ``cfg.tap_major_features`` and ``dflash_taps`` on ``PYTHONPATH`` (``tt-train/sources``).
"""

from __future__ import annotations

import os
import queue
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field

import numpy as np
import torch

import ttnn
import ttml

from . import DFlash2Config, _dp_size, _tp_size, make_batch


def command_queues() -> int:
    """Command queues to open the device with: ``TTML_NUM_COMMAND_QUEUES`` (1 or 2, default 1). Two let
    ``upload="overlap"`` write the next micro-batch on CQ1 while CQ0 computes."""
    n = os.environ.get("TTML_NUM_COMMAND_QUEUES", "") or "1"
    if n not in ("1", "2"):
        raise ValueError(f"TTML_NUM_COMMAND_QUEUES must be 1 or 2, got {n!r}")
    return int(n)


@dataclass
class IngestStats:
    micro_batches: int = 0
    wait_taps_s: float = 0.0  # next_batch waiting for the background work (starvation shows here)
    upload_s: float = 0.0  # main thread: host -> device (incl. the sync that releases the staging buffer)
    background_s: float = 0.0  # background: scatter (+ host tensor build with upload="from_torch"), overlapped
    verified: int = 0  # micro-batches whose sampled devices were read back and matched bit for bit
    upload_fallback: str = ""  # why the borrowed upload was abandoned for from_torch, if it was
    upload_each: list = field(default_factory=list)  # every micro-batch's upload time (s)
    wait_each: list = field(default_factory=list)  # every micro-batch's wait for its taps (s), wherever it happened
    prefetch_s: float = 0.0  # upload="overlap": main thread in prefetch() issuing the CQ1 copy, while CQ0 computes


class TapIngest:
    def __init__(
        self,
        cfg: DFlash2Config,
        sequences: int,
        context: int,
        ring_path: str = "/dev/shm/dflash_taps_ring",
        ring_slots: int = 3,
        timeout_s: float = 300.0,
        threads: int = 8,
        upload: str = "borrowed",
        verify_every: int = 0,
        layout: str = "rows",
        stall_s: float | None = None,
    ):
        """``verify_every``: every that many micro-batches (and always micro-batches 2 and 3, each staging buffer's first
        reuse), read back the first and last mesh device's taps after the upload and compare them bit for bit with what
        the receiver delivered (0: never). ``layout``: the ring slots' layout, "rows" (``[N, T, C, H]``, scattered here)
        or "device" (the receiver lands the per-device layout; needs ``ring_slots`` >= 4 with ``upload="overlap"``).
        ``stall_s``: fail when the receiver's heartbeat is older than this (None: only ``timeout_s``)."""
        from dflash_taps.layout import ShardScatter, sharded_shape
        from dflash_taps.shm_ring import ShmTapRing

        if not cfg.tap_major_features:
            raise ValueError("streamed taps are tap-major: set DFlash2Config.tap_major_features")
        if upload not in ("borrowed", "from_torch", "overlap"):
            raise ValueError(f"upload must be 'borrowed', 'from_torch' or 'overlap', got {upload!r}")
        if layout not in ("rows", "device"):
            raise ValueError(f"layout must be 'rows' or 'device', got {layout!r}")
        if layout == "device" and ring_slots < (4 if upload == "overlap" else 3):
            raise ValueError(f"layout 'device' with upload {upload!r} holds ring slots while uploading: use more slots")
        self.layout = layout
        self.dp, self.tp = _dp_size(), _tp_size()
        if sequences % self.dp or cfg.target_hidden_size % self.tp:
            raise ValueError(f"{sequences} sequences / {cfg.target_hidden_size} columns do not split over dp x tp")
        self.cfg, self.sequences, self.context, self.upload = cfg, sequences, context, upload
        self.per, self.h, self.verify_every, self.timeout_s = (
            sequences // self.dp,
            cfg.target_hidden_size // self.tp,
            verify_every,
            timeout_s,
        )
        self.device = ttml.autograd.AutoContext.get_instance().get_device()
        self.ring = ShmTapRing(
            ring_path,
            ring_slots,
            sequences,
            cfg.num_taps,
            context,
            cfg.target_hidden_size,
            create=True,
            timeout_s=timeout_s,
            layout=layout,
            dp=self.dp,
            stall_s=stall_s,
        )
        self._free_staging: queue.Queue = queue.Queue()
        if layout == "rows":
            shape = sharded_shape(sequences, cfg.num_taps, context, cfg.target_hidden_size, self.dp, self.tp)
            self._staging = [np.empty(shape, np.uint16) for _ in range(2)]  # the background fills one while one uploads
            for k in range(2):
                self._free_staging.put(k)
            self._scatter = ShardScatter(self.dp, self.tp, threads)
        self._pool = ThreadPoolExecutor(threads)
        self._order = self._mesh_order()
        self._ready: queue.Queue = queue.Queue(maxsize=1)
        self._stop = threading.Event()
        self._thread = None
        self.mb = 0
        self.stats = IngestStats()
        # upload="overlap": two persistent device buffers, each one's last CQ1 write and last CQ0 read events, the
        # buffer the previous micro-batch used, and the prefetched micro-batch.
        self._dev = [None, None]
        self._write_ev = [None, None]
        self._read_ev = [None, None]
        self._last_k = None
        self._prefetched = None
        self.cache: dict = {}  # make_batch's per-run constants (context RoPE table, row weights, mask key positions)

    def _mesh_order(self) -> list:
        """(replica, TP device) of each mesh coordinate, in row-major coordinate order (the shards' order)."""
        mesh = ttml.maybe_mesh()
        if mesh is None:
            return [(0, 0)]
        names, shape = list(mesh.axis_names), list(mesh.shape)
        order = []
        for flat in range(int(np.prod(shape))):
            coord = np.unravel_index(flat, shape)
            order.append(
                (
                    int(coord[names.index("dp")]) if "dp" in names else 0,
                    int(coord[names.index("tp")]) if "tp" in names else 0,
                )
            )
        return order

    def _src(self, k: int) -> np.ndarray:
        """Micro-batch source ``k``: staging buffer ``k`` (layout "rows") or micro-batch ``k``'s ring slot ("device")."""
        return self._staging[k] if self.layout == "rows" else self.ring.taps[self.ring.slot(k)]

    def _release(self, k: int) -> None:
        """Source ``k`` has been read by its upload: back to the background thread, or the slot to the receiver."""
        if self.layout == "rows":
            self._free_staging.put(k)
        else:
            self.ring.consume(k)

    def _chunks(self, k: int) -> list:
        """Each device's contiguous ``[N/dp, T, C, h]`` chunk of source ``k``, in mesh order (views)."""
        view = self._src(k).reshape(self.dp, self.tp, self.per, self.cfg.num_taps, self.context, self.h)
        return [view[r, d] for r, d in self._order]

    # --- background: host-only -----------------------------------------------------------------------------------

    def _prepare(self, mb: int):
        entry = self.ring.wait(mb)
        taps = entry.pop("taps")
        if self.layout == "rows":
            k = self._free_staging.get()
            self._scatter(taps, self._staging[k])
            self.ring.consume(mb)  # copied out: the receiver may refill the slot
        else:
            k = mb  # already in the per-device layout, in its ring slot
        # Micro-batch k uses staging buffer k % 2, refilled two micro-batches after its last upload. Micro-batches 2 and
        # 3 are each buffer's first reuse: always checked, so a refill that raced the previous upload would show.
        if self.verify_every and (mb % self.verify_every == 0 or mb in (2, 3)):
            chunks = self._chunks(k)
            entry["expected"] = {0: chunks[0].copy(), -1: chunks[-1].copy()}
        host = None
        if self.upload == "from_torch":
            host = self._host_tensor(k)
            self._release(k)
        return k, host, entry

    def _host_tensor(self, k: int):
        """Staging buffer ``k`` as a host tensor, one ``from_torch`` copy per chunk (host-only; no device handle)."""
        shards = list(
            self._pool.map(
                lambda c: ttnn.from_torch(
                    torch.from_numpy(c).view(torch.bfloat16), dtype=ttnn.bfloat16, layout=ttnn.ROW_MAJOR_LAYOUT
                ),
                self._chunks(k),
            )
        )
        return shards[0] if len(shards) == 1 else ttnn.from_host_shards(shards, ttnn.MeshShape(*ttml.mesh().shape))

    def _run(self):
        mb = 0
        while not self._stop.is_set():
            try:
                a = time.perf_counter()
                k, host, entry = self._prepare(mb)
                entry["background_s"] = time.perf_counter() - a
                self._ready.put((k, host, entry))
            except BaseException as e:  # noqa: BLE001  (handed to the main thread)
                self._ready.put((None, None, e))
                return
            mb += 1

    # --- main thread -------------------------------------------------------------------------------------------

    def forward(self, taps: np.ndarray, mb_index: int, seq_ids, valid_rows, tokens) -> None:
        """Publish a micro-batch from this process, as the receiver would (tests): ``taps`` ``[N, T, C, H]`` bf16 bits
        (placed in the per-device layout when the ring has it)."""
        deadline = time.monotonic() + self.timeout_s
        while not self.ring.can_fill(mb_index):
            if time.monotonic() > deadline:
                raise TimeoutError(f"tap ring: no free slot for micro-batch {mb_index}")
            time.sleep(0.001)
        slot, taps = self.ring.taps[self.ring.slot(mb_index)], np.asarray(taps).view(np.uint16)
        if self.layout == "rows":
            slot[:] = taps
        else:  # where the receiver would land each TP segment
            view = slot.reshape(self.dp, self.tp, self.per, self.cfg.num_taps, self.context, self.h)
            for r in range(self.dp):
                for d in range(self.tp):
                    view[r, d] = taps[r * self.per : (r + 1) * self.per, :, :, d * self.h : (d + 1) * self.h]
        self.ring.publish(mb_index, seq_ids, np.zeros(len(seq_ids), np.uint64), valid_rows, tokens)

    def _start(self) -> None:
        if self._thread is None:
            self._thread = threading.Thread(target=self._run, daemon=True)
            self._thread.start()

    def prefetch(self) -> None:
        """``upload="overlap"``: start copying the next micro-batch to the device on CQ1, overlapping the compute already
        enqueued on CQ0. Call it after enqueuing a micro-batch's forward and backward, before synchronizing. A no-op
        for the other upload modes, or if the next micro-batch is already prefetched."""
        if self.upload != "overlap" or self._prefetched is not None:
            return
        self._start()
        t0 = time.perf_counter()
        try:
            k, _, entry = self._ready.get(timeout=self.timeout_s)
        except queue.Empty:
            raise TimeoutError(f"micro-batch {self.mb}: no taps in {self.timeout_s:.0f} s (sidecar stalled?)") from None
        if k is None:
            raise RuntimeError(f"preparing micro-batch {self.mb}'s taps failed") from entry
        t1 = time.perf_counter()
        self.stats.wait_each.append(t1 - t0)
        if self._last_k is not None:  # everything enqueued on CQ0 so far includes the previous micro-batch's reads
            self._read_ev[self._last_k] = ttnn.record_event(self.device, 0)
        b = k % 2  # the device buffer: they alternate
        host = ttml.core.distributed.borrowed_shards_host(self._chunks(k))
        if self._dev[b] is None:  # first use of this buffer: allocate it with a plain upload on CQ0
            self._dev[b] = ttnn.to_device(host, self.device)
            self._write_ev[b] = None
        else:
            ttnn.wait_for_event(1, self._read_ev[b])  # CQ0 has finished with the buffer's previous contents
            ttnn.copy_host_to_device_tensor(host, self._dev[b], 1)
            self._write_ev[b] = ttnn.record_event(self.device, 1)
        self._prefetched = (k, host, entry, t1 - t0, time.perf_counter() - t1)

    def _next_batch_overlap(self, anchors):
        if self._prefetched is None:  # the first micro-batch, or a loop that does not call prefetch()
            self.prefetch()
        k, host, entry, wait_s, issue_s = self._prefetched
        self._prefetched = None
        t0 = time.perf_counter()
        b = k % 2
        if self._write_ev[b] is not None:
            ttnn.wait_for_event(0, self._write_ev[b])  # CQ0 reads the buffer only after the CQ1 write
            ttnn.event_synchronize(self._write_ev[b])  # the write has read the source: it may be refilled
        else:
            ttnn.synchronize_device(self.device)  # the first, plain upload of this buffer
        del host
        self._release(k)
        taps = self._dev[b]
        t1 = time.perf_counter()
        if "expected" in entry:
            self._verify(taps, entry.pop("expected"))
        anchors, weights, extra = self._plan(anchors, entry)
        batch = make_batch(
            self.cfg, None, entry["tokens"], anchors, taps_device=taps, cache=self.cache, weights=weights, **extra
        )
        self._last_k = b
        self.stats.micro_batches += 1
        self.stats.wait_taps_s += wait_s
        self.stats.upload_s += t1 - t0  # what is left on the critical path; the CQ1 copy itself overlapped
        self.stats.upload_each.append(t1 - t0)
        self.stats.background_s += entry.pop("background_s", 0.0)
        self.stats.prefetch_s += issue_s
        self.mb += 1
        return batch, entry

    @staticmethod
    def _plan(anchors, entry):
        """(anchors, weights, extra make_batch arguments): ``anchors`` as given, or a function of the valid rows
        returning anchors, or a ``BatchPlan`` (a function of the whole ring entry returning ``(anchors, weights)`` or
        ``(anchors, weights, kwargs)``: per-sequence anchors ``[N, blocks]``, row weights ``[N, rows]`` and further
        ``make_batch`` arguments such as the target's labels)."""
        if isinstance(anchors, BatchPlan):
            out = anchors(entry)
            return out if len(out) == 3 else (*out, {})
        if callable(anchors):
            return anchors(entry["valid_rows"]), None, {}
        return anchors, None, {}

    def next_batch(self, anchors):
        """The next micro-batch's ``DFlash2Batch`` and its ring entry (sequence ids, dataset indices, valid rows,
        tokens). ``anchors``: an array, a function of the micro-batch's valid rows returning one, or a ``BatchPlan``."""
        if self.upload == "overlap":
            return self._next_batch_overlap(anchors)
        self._start()
        t0 = time.perf_counter()
        try:
            k, host, entry = self._ready.get(timeout=self.timeout_s)
        except queue.Empty:
            raise TimeoutError(f"micro-batch {self.mb}: no taps in {self.timeout_s:.0f} s (sidecar stalled?)") from None
        if k is None:
            raise RuntimeError(f"preparing micro-batch {self.mb}'s taps failed") from entry
        t1 = time.perf_counter()
        self.stats.wait_each.append(t1 - t0)
        # Staging buffer k goes back to the background thread exactly once: here, unless the background already built
        # the host tensor from it (and freed it then).
        free_here = host is None
        taps = None
        if self.upload == "borrowed":
            try:
                taps = ttml.core.distributed.borrowed_shards_to_device(self._chunks(k))
                ttnn.synchronize_device(self.device)  # the upload has read the staging buffer: it may be refilled
            except Exception as e:  # noqa: BLE001  (keep the run going on the slower path, and say so)
                self.stats.upload_fallback = f"micro-batch {self.mb}: {str(e).splitlines()[0][:300]}"
                print(
                    f"[tap-ingest] borrowed upload failed ({self.stats.upload_fallback}); using from_torch from now on",
                    flush=True,
                )
                self.upload = "from_torch"  # the background thread builds host tensors from its next micro-batch on
        if taps is None:
            if host is None:  # prepared for the borrowed path: build its host tensor here
                host = self._host_tensor(k)
            taps = ttnn.to_device(host, self.device)
            del host
        if free_here:
            self._release(k)
        t2 = time.perf_counter()
        if "expected" in entry:
            self._verify(taps, entry.pop("expected"))
        anchors, weights, extra = self._plan(anchors, entry)
        batch = make_batch(
            self.cfg, None, entry["tokens"], anchors, taps_device=taps, cache=self.cache, weights=weights, **extra
        )
        self.stats.micro_batches += 1
        self.stats.wait_taps_s += t1 - t0
        self.stats.upload_s += t2 - t1
        self.stats.upload_each.append(t2 - t1)
        self.stats.background_s += entry.pop("background_s", 0.0)
        self.mb += 1
        return batch, entry

    def _verify(self, taps, expected: dict) -> None:
        devs = ttnn.get_device_tensors(taps) if len(self._order) > 1 else [taps]
        for i, want in expected.items():
            got = ttnn.to_torch(devs[i]).contiguous().view(torch.int16).numpy().view(np.uint16).reshape(want.shape)
            if not np.array_equal(got, want):
                bad = np.argwhere(got != want)[0]
                raise RuntimeError(
                    f"micro-batch {self.mb}: device {self._order[i]} taps differ from the delivered bytes at {tuple(bad)}"
                )
        self.stats.verified += 1

    def close(self):
        self._stop.set()


class BatchPlan:
    """Wraps ``fn(entry) -> (anchors, weights[, make_batch kwargs])`` so ``TapIngest.next_batch`` passes it the ring
    entry (``seq_ids``,
    ``valid_rows``, ``tokens``) rather than only the valid rows: the trainer looks each sequence's loss mask up by its
    id and draws its anchors (``recipe.sample_anchor_positions``) and weights."""

    def __init__(self, fn):
        self.fn = fn

    def __call__(self, entry):
        return self.fn(entry)


def shared_anchors(rng: np.random.Generator, cfg: DFlash2Config, valid_rows, blocks: int) -> np.ndarray:
    """Sorted anchors shared by every sequence of a micro-batch, with every block inside the shortest one."""
    hi = int(np.min(valid_rows)) - cfg.block_size
    if hi - 1 < blocks:
        raise ValueError(f"{blocks} blocks of {cfg.block_size} do not fit {int(np.min(valid_rows))} valid rows")
    return np.sort(rng.choice(np.arange(1, hi), blocks, replace=False))
