# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0
"""dnij port (DS41F-0183) option A: the host bridge from THEIR runner's layer-completion ring to the layer-ack COUNTER our
deployed tt-d-gen reads. ttnn-free (stdlib + loguru), so it runs and is tested on a CPU.

The two channels (both POSIX shm under /dev/shm, both x86-64 little endian):

* IN, THEIR scheduler-facing ring ``/tt_prefill_layer_completions_<svc>`` (this tree: prefill_runner.py:1502 names it via
  layer_completion_ring_reader.scheduler_shm_name; the master LayerCompletionRouter creates it, layer_completion_router.cpp:
  29-38, and forwards every rank's records into it AS THEY ARRIVE, :159-188, no reordering). Layout 'LCQR'
  (layer_completion_ring_layout.hpp:89-133): a 128-byte header {u64 enqueue_pos @0, u64 dequeue_pos @64, u32 capacity @72,
  u32 magic @76, u32 completions_per_chunk @80} and 1024 cells of 64 bytes {u64 sequence @0, 32-byte message @8}, a Vyukov
  bounded queue (layer_completion_queue.cpp:119-161). Message (layer_completion_message.hpp:23-48): u32 slot_id, pos_start,
  pos_end, layer_start, layer_end, flags, u64 host_timestamp_ns; one record per span, [l, l + 1) per layer from the host
  sink (layer_completion_ring_writer.py:49-55; the shim's AckSink, runtime.py:168-181).
* OUT, OUR counter ``/tt_prefill_layer_acks_<svc>`` (tt-d-gen e3364b9df engine/tools/disagg_node.cpp:252, the serving
  config's device.prefill.ack_shm_name), tt-metal-v41-main's InterProcessCounterSegment (inter_process_counter_layout.hpp:
  53-89): {u32 producer_counter @0, u32 consumer_cursor @64, u32 prior_clean_shutdown @68}, 128 bytes. The bridge is the
  OWNER (inter_process_counter_channel.cpp:50-97: O_CREAT|O_EXCL, ftruncate, prior_clean_shutdown = 1; :198-204 inject =
  producer_counter += n; :249-277 shutdown = munmap + shm_unlink). tt-d-gen is the connector: PrefillPipeline attaches
  before the H2D service (prefill_pipeline.cpp:113-119), drops what is already there (:80-83), and each poll() takes
  producer_counter - consumer_cursor (:182-187, channel .cpp:206-223).

What the counter MEANS to tt-d-gen (engine/src/runtime/prefill_reader.cpp:126-232): every ack is "layer
``acks_for_head_chunk_`` of the OLDEST chunk it pushed is done" -- that index is the layer the KV Manager sends (:166) -- and
``layers_per_chunk`` (40) acks retire that chunk (:173-178; on its last chunk the burst seals / PREFILL_DONE). The counter
carries no identity, so the n-th ack must be exactly the n-th (chunk, layer) in (push order, layer order). Our build's
master router gets that by sequencing on seq = request_id * num_layers + ack_idx (tt-metal-1017-serve prefill_runner.py:
162-171) through LayerCompletionReorderBuffer (tt-metal-v41-main layer_completion_reorder_buffer.cpp:11-42: inject only a
contiguous run, layer_completion_router.cpp:83-89). Their ring has no seq, so ``AckSequencer`` rebuilds it:

* chunk order = order of FIRST APPEARANCE of a chunk key (slot, pos_start, pos_end) in the ring. Exact for one rank (the
  dnij shim is single-rank, runtime.py:234-238): the runner computes chunks in H2D order = tt-d-gen's push order and acks
  each chunk's 40 layers before it reads the next. (A multi-rank pipeline would need rank 0's records of chunk c to reach
  the master before any record of chunk c + 1; not needed here, and the shim refuses more than one rank.)
* within a chunk, spans may arrive in any order; the head chunk releases acks only over its contiguous covered prefix
  0..k, so ack k never runs ahead of a layer < k. A later chunk's records wait (bounded by ``max_open_chunks``).
* a key may come round again (a slot's next request): a record goes to the OLDEST open instance of its key whose span it
  does not overlap, else opens a new instance; a PARTIAL overlap, a span outside [0, layers_per_chunk), more open chunks
  than ``max_open_chunks``, or a second consumer on the ring is an AckProtocolError: the bridge stops injecting (an ack
  that lies would migrate KV the device has not written) and ``check()`` re-raises it in the runner.

Failure behaviour: a stall (the head chunk missing a record, e.g. a rank died) holds every later ack, exactly like our
reorder buffer (its header's LIMITATION note); it is logged after ``stall_warn_s`` and tt-d-gen's health_stall_ms fails the
request -- never skipped. If the bridge falls behind, nothing is lost: their scheduler ring (1024 records) backpressures
the master router, then the rank ring (1024), then the runtime's sink spins (layer_completion_ring_writer.py:18-34), i.e.
the prefill slows to the bridge's pace. The counter itself is unbounded (u32, wraps mod 2^32 like the C++).

Threading / lifecycle: one daemon thread in the runner process (``AckBridge.start``), started by the shim when their
runner hands it its sink (after the router created the ring, before the table / 'entering request loop'), stopped at
interpreter exit (after the runner's finally has stopped the router, so the router's teardown flush is drained). See
``start_from_env`` and runtime.DnijPortRuntime.set_layer_completion_sink. The bridge is THE consumer of the scheduler ring:
never run it with another drain of that ring (prefill_producer.py / migration_driver.py), they would split the records.

Atomicity without a C extension: the bridge is the only writer of producer_counter and the only consumer of the ring, so
every compare-and-swap of the C++ is uncontended and becomes a plain store; each load / store is one aligned 4- or 8-byte
access through ctypes (x86-64 TSO gives the acquire / release order the C++ asks for)."""

from __future__ import annotations

import ctypes
import mmap
import os
import struct
import threading
import time
from collections import deque

from loguru import logger

ENV_ENABLE = "DNIJ_ACK_BRIDGE"  # "1": the shim starts the bridge when THEIR runner hands it a LayerCompletionSink
ENV_RING = "DNIJ_ACK_BRIDGE_RING"  # override of the ring name (default their scheduler_shm_name(service_id))
ENV_COUNTER = "DNIJ_ACK_BRIDGE_COUNTER"  # override of the counter name (default /tt_prefill_layer_acks_<service_id>)
ENV_CONNECT_S = "DNIJ_ACK_BRIDGE_CONNECT_S"  # how long to wait for the ring (default 30 s, as their runner's connect)

# ---- THEIR ring (tt-metal-dnij layer_completion_ring_layout.hpp / layer_completion_message.hpp) ----------------------------
LCQR_MAGIC = 0x4C435152  # 'LCQR'
LCQR_CAPACITY = 1024
LCQR_MASK = LCQR_CAPACITY - 1
HDR_ENQUEUE, HDR_DEQUEUE, HDR_CAPACITY, HDR_MAGIC, HDR_CPC = 0, 64, 72, 76, 80
CELLS_OFFSET, CELL_BYTES, CELL_MSG = 128, 64, 8
RING_BYTES = CELLS_OFFSET + LCQR_CAPACITY * CELL_BYTES  # 65664 (static_assert, layout .hpp:133)
MSG = struct.Struct("<6IQ")  # slot_id pos_start pos_end layer_start layer_end flags host_timestamp_ns (32 bytes)
SENTINEL = 0xFFFFFFFF  # flags of an end-of-stream record (never forwarded into the scheduler ring)

# ---- OUR counter (tt-metal-v41-main inter_process_counter_layout.hpp) --------------------------------------------------------
CTR_PRODUCER, CTR_CURSOR, CTR_CLEAN, CTR_BYTES = 0, 64, 68, 128


class AckProtocolError(RuntimeError):
    """A record the counter cannot represent truthfully (see the module docstring)."""


def shm_path(name: str) -> str:
    """/dev/shm path of a POSIX shm name (glibc's shm_open: a leading '/', no other '/')."""
    if not name.startswith("/") or "/" in name[1:] or len(name) < 2:
        raise ValueError(f"shm name {name!r}: must start with '/' and contain no other '/'")
    return "/dev/shm" + name


def counter_name(service_id: str) -> str:
    """The counter tt-d-gen reads (disagg_node.cpp:252; prefill.json device.prefill.ack_shm_name)."""
    return f"/tt_prefill_layer_acks_{service_id}"


class _Shm:
    """One MAP_SHARED mapping with aligned u32 / u64 accessors (single ctypes loads / stores)."""

    def __init__(self, name: str, mm: mmap.mmap):
        self.name, self.mm = name, mm

    def u32(self, off: int) -> int:
        return ctypes.c_uint32.from_buffer(self.mm, off).value

    def set_u32(self, off: int, v: int) -> None:
        ctypes.c_uint32.from_buffer(self.mm, off).value = v & 0xFFFFFFFF

    def u64(self, off: int) -> int:
        return ctypes.c_uint64.from_buffer(self.mm, off).value

    def set_u64(self, off: int, v: int) -> None:
        ctypes.c_uint64.from_buffer(self.mm, off).value = v & 0xFFFFFFFFFFFFFFFF

    def close(self) -> None:
        if self.mm is not None and not self.mm.closed:
            self.mm.close()

    @staticmethod
    def create(name: str, size: int) -> "_Shm":
        fd = os.open(shm_path(name), os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC, 0o600)
        try:
            os.ftruncate(fd, size)  # zero-filled
            mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        except BaseException:
            os.close(fd)
            os.unlink(shm_path(name))
            raise
        os.close(fd)
        return _Shm(name, mm)

    @staticmethod
    def open(name: str, size: int) -> "_Shm":
        fd = os.open(shm_path(name), os.O_RDWR | os.O_NOFOLLOW | os.O_CLOEXEC)
        try:
            have = os.fstat(fd).st_size
            if have < size:
                raise ValueError(f"{name}: {have} bytes, expected >= {size}")
            mm = mmap.mmap(fd, size, mmap.MAP_SHARED, mmap.PROT_READ | mmap.PROT_WRITE)
        finally:
            os.close(fd)
        return _Shm(name, mm)


class LcqrRing:
    """THEIR LayerCompletionQueue (layer_completion_queue.cpp) in Python: ``connect`` + ``try_pop`` for the bridge (the
    one consumer), ``create`` + ``try_push`` (one producer) for tests. ``try_pop`` returns their binding's tuple
    (ttnn-nanobind/layer_completion.cpp try_pop): (slot_id, pos_start, pos_end, layer_start, layer_end,
    host_timestamp_ns)."""

    def __init__(self, shm: _Shm, owner: bool):
        self._shm, self.owner = shm, owner
        self.name = shm.name
        self._next_pop = None  # the dequeue_pos this consumer last wrote (a second consumer moves it)
        self.sentinels = 0

    @classmethod
    def create(cls, name: str, completions_per_chunk: int) -> "LcqrRing":
        """layer_completion_queue.cpp:47-69 (NamedShm::create zero-fills; the magic is published last)."""
        if completions_per_chunk <= 0:
            raise ValueError("completions_per_chunk must be > 0")
        shm = _Shm.create(name, RING_BYTES)
        shm.set_u64(HDR_ENQUEUE, 0)
        shm.set_u64(HDR_DEQUEUE, 0)
        shm.set_u32(HDR_CAPACITY, LCQR_CAPACITY)
        shm.set_u32(HDR_CPC, completions_per_chunk)
        for i in range(LCQR_CAPACITY):
            shm.set_u64(CELLS_OFFSET + i * CELL_BYTES, i)
        shm.set_u32(HDR_MAGIC, LCQR_MAGIC)
        return cls(shm, owner=True)

    @classmethod
    def connect(cls, name: str, timeout_s: float = 30.0, init_grace_s: float = 2.0) -> "LcqrRing":
        """layer_completion_queue.cpp:71-115: wait for the segment, then for its magic (bounded by the grace), validate."""
        path, deadline = shm_path(name), time.monotonic() + timeout_s
        while not os.path.exists(path):
            if time.monotonic() >= deadline:
                raise TimeoutError(f"LcqrRing.connect: {name} did not appear within {timeout_s} s")
            time.sleep(0.005)
        grace = min(deadline, time.monotonic() + init_grace_s)
        while True:
            try:
                shm = _Shm.open(name, RING_BYTES)
            except (OSError, ValueError) as e:
                if time.monotonic() >= grace:
                    raise ValueError(f"LcqrRing.connect: {name} is not a layer-completion ring ({e})") from e
                time.sleep(0.005)
                continue
            magic, cap, cpc = shm.u32(HDR_MAGIC), shm.u32(HDR_CAPACITY), shm.u32(HDR_CPC)
            if magic == 0 and time.monotonic() < grace:
                shm.close()
                time.sleep(0.005)
                continue
            if magic != LCQR_MAGIC or cap != LCQR_CAPACITY or cpc == 0:
                shm.close()
                raise ValueError(
                    f"LcqrRing.connect: {name} is not a layer-completion ring (magic={magic:#x} capacity={cap} "
                    f"completions_per_chunk={cpc})"
                )
            return cls(shm, owner=False)

    @property
    def completions_per_chunk(self) -> int:
        return self._shm.u32(HDR_CPC)

    def positions(self) -> tuple:
        """(enqueue_pos, dequeue_pos): records ever pushed / popped."""
        return self._shm.u64(HDR_ENQUEUE), self._shm.u64(HDR_DEQUEUE)

    def try_push(self, slot_id, pos_start, pos_end, layer_start, layer_end, flags=0, host_timestamp_ns=None) -> bool:
        """layer_completion_queue.cpp:119-139 for ONE producer (the CAS on enqueue_pos is then a store). False = full."""
        s = self._shm
        pos = s.u64(HDR_ENQUEUE)
        cell = CELLS_OFFSET + (pos & LCQR_MASK) * CELL_BYTES
        diff = s.u64(cell) - pos
        if diff < 0:
            return False
        if diff > 0:
            raise AckProtocolError(f"{self.name}: cell ahead of enqueue_pos {pos}: a second producer")
        ts = time.time_ns() if host_timestamp_ns is None else host_timestamp_ns
        s.set_u64(HDR_ENQUEUE, pos + 1)
        s.mm[cell + CELL_MSG : cell + CELL_MSG + MSG.size] = MSG.pack(
            slot_id, pos_start, pos_end, layer_start, layer_end, flags, ts
        )
        s.set_u64(cell, pos + 1)  # publish (release: x86 keeps the message stores before it)
        return True

    def try_pop(self):
        """layer_completion_queue.cpp:141-161 for ONE consumer. None = empty. Sentinel cells are skipped and counted."""
        s = self._shm
        while True:
            pos = s.u64(HDR_DEQUEUE)
            if self._next_pop is not None and pos != self._next_pop:
                raise AckProtocolError(
                    f"{self.name}: dequeue_pos moved {self._next_pop} -> {pos} under the bridge: a second consumer is "
                    "draining the ring (prefill_producer / migration_driver?)"
                )
            cell = CELLS_OFFSET + (pos & LCQR_MASK) * CELL_BYTES
            diff = s.u64(cell) - (pos + 1)
            if diff < 0:
                return None
            if diff > 0:
                raise AckProtocolError(f"{self.name}: cell ahead of dequeue_pos {pos}: a second consumer")
            msg = MSG.unpack(s.mm[cell + CELL_MSG : cell + CELL_MSG + MSG.size])
            s.set_u64(HDR_DEQUEUE, pos + 1)
            s.set_u64(cell, pos + LCQR_CAPACITY)  # hand the cell back to the producers (release)
            self._next_pop = pos + 1
            if msg[5] == SENTINEL:
                self.sentinels += 1
                continue
            return msg[:5] + (msg[6],)

    def shutdown(self) -> None:
        """Owner: unmap + unlink; connector: unmap (layer_completion_queue.cpp:163-174)."""
        self._shm.close()
        if self.owner:
            try:
                os.unlink(shm_path(self.name))
            except FileNotFoundError:
                pass


class AckCounter:
    """OWNER side of tt-metal-v41-main's InterProcessCounterChannel (the module docstring), one writer."""

    def __init__(self, shm: _Shm):
        self._shm, self.name = shm, shm.name
        self.injected = 0  # acks injected by this owner (Python int, no wrap)
        self._closed = False

    @classmethod
    def create(cls, name: str, *, unlink_stale: bool = True) -> "AckCounter":
        """inter_process_counter_channel.cpp:50-97. A segment left by a prior run is unlinked first (the owner's job:
        the C++ throws EEXIST, and both runners unlink it before creating the router, prefill_runner.py:1536 here,
        tt-metal-1017-serve prefill_runner.py:833)."""
        path = shm_path(name)
        if unlink_stale and os.path.exists(path):
            logger.warning(f"[ack-bridge] removing stale layer-ack counter {path} from a prior run")
            os.unlink(path)
        shm = _Shm.create(name, CTR_BYTES)
        shm.set_u32(CTR_CLEAN, 1)  # no predecessor connector, so the first one reads a clean prior shutdown
        return cls(shm)

    def inject(self, n: int) -> None:
        if n < 0:
            raise ValueError(n)
        if n:
            self._shm.set_u32(CTR_PRODUCER, self._shm.u32(CTR_PRODUCER) + n)  # sole writer: = fetch_add(n)
            self.injected += n

    @property
    def producer_counter(self) -> int:
        return self._shm.u32(CTR_PRODUCER)

    def shutdown(self) -> None:
        """munmap + shm_unlink (channel .cpp:249-277); idempotent. A connected tt-d-gen keeps its own mapping."""
        if self._closed:
            return
        self._closed = True
        self._shm.close()
        try:
            os.unlink(shm_path(self.name))
        except FileNotFoundError:
            pass


class _Open:
    """One in-flight chunk instance."""

    __slots__ = ("key", "covered", "n", "since")

    def __init__(self, key: tuple, layers: int):
        self.key, self.covered, self.n, self.since = key, bytearray(layers), 0, time.monotonic()


class AckSequencer:
    """Their records -> the number of acks tt-d-gen may take now (the module docstring). Pure logic, no shm."""

    def __init__(self, layers_per_chunk: int, *, max_open_chunks: int = 4096):
        if layers_per_chunk <= 0:
            raise ValueError("layers_per_chunk must be > 0")
        self.layers = int(layers_per_chunk)
        self.max_open = int(max_open_chunks)
        self._open = deque()  # chunk instances in first-appearance order; [0] = the head (tt-d-gen's FIFO head)
        self._by_key = {}  # key -> deque of its open instances, oldest first
        self.head_acked = 0  # acks already released for the head chunk
        self.acked = 0  # acks released in total
        self.records = 0
        self.retired = 0
        self.last_progress = time.monotonic()

    @property
    def open_chunks(self) -> int:
        return len(self._open)

    def push(self, slot_id: int, pos_start: int, pos_end: int, layer_start: int, layer_end: int) -> int:
        key, l0, l1 = (int(slot_id), int(pos_start), int(pos_end)), int(layer_start), int(layer_end)
        if not 0 <= l0 < l1 <= self.layers:
            raise AckProtocolError(
                f"chunk {key}: layer span [{l0}, {l1}) outside [0, {self.layers}) (tt-d-gen layers_per_chunk)"
            )
        inst = None
        for c in self._by_key.get(key, ()):
            hit = sum(c.covered[l0:l1])
            if hit == 0:
                inst = c
                break
            if hit != l1 - l0:
                raise AckProtocolError(f"chunk {key}: layer span [{l0}, {l1}) partly overlaps layers already acked")
        if inst is None:
            if len(self._open) >= self.max_open:
                raise AckProtocolError(
                    f"{len(self._open)} chunks open behind head {self._open[0].key} "
                    f"({self.head_acked}/{self.layers} acked): a record is lost"
                )
            inst = _Open(key, self.layers)
            self._open.append(inst)
            self._by_key.setdefault(key, deque()).append(inst)
        inst.covered[l0:l1] = b"\x01" * (l1 - l0)
        inst.n += l1 - l0
        self.records += 1
        return self._advance()

    def _advance(self) -> int:
        delta = 0
        while self._open:
            head, p = self._open[0], self.head_acked
            while p < self.layers and head.covered[p]:
                p += 1
            delta += p - self.head_acked
            self.head_acked = p
            if p < self.layers:
                break
            self._open.popleft()
            same = self._by_key[head.key]
            assert same[0] is head
            same.popleft()
            if not same:
                del self._by_key[head.key]
            self.head_acked = 0
            self.retired += 1
        if delta:
            self.acked += delta
            self.last_progress = time.monotonic()
        return delta

    def snapshot(self, limit: int = 8) -> str:
        parts = [
            f"{c.key}: {self.head_acked if i == 0 else 0} acked / {c.n} covered of {self.layers}"
            for i, c in enumerate(list(self._open)[:limit])
        ]
        more = len(self._open) - limit
        return "[" + "; ".join(parts) + (f"; +{more} more" if more > 0 else "") + "]"


class AckBridge:
    """ring -> AckSequencer -> counter, on a daemon thread (``start``) or pumped by hand (``pump``, tests)."""

    def __init__(self, ring, counter: AckCounter, layers_per_chunk: int, *, poll_s=0.0005, stall_warn_s=60.0, **kw):
        self.ring, self.counter = ring, counter
        self.seq = AckSequencer(layers_per_chunk, **kw)
        self.poll_s, self.stall_warn_s = float(poll_s), float(stall_warn_s)
        # DS41F-0178 (12-13): the CALLER's flush after every chunk sleeps in steps of this (DNIJ_ACK_FLUSH_POLL_US; default
        # = poll_s, as before). One 0.5 ms step was ~0.7 ms a chunk on the serving runner (py-spy); the records usually
        # arrive within tens of microseconds. The daemon thread keeps poll_s.
        v = os.environ.get("DNIJ_ACK_FLUSH_POLL_US")
        self.flush_poll_s = self.poll_s if v is None else max(0.0, float(v)) * 1e-6
        # worst (pop time - their host_timestamp_ns): the bridge's added latency, measured per record
        self.max_lag_ns = 0
        self._stop = threading.Event()
        self._lock = threading.Lock()  # pump() from the thread and from stop() never interleave
        self._error = None
        self._thread = None
        self._stall_logged_for = None
        self._stopped = False
        self._logged_retired = 0  # chunks retired at the last progress line

    def pump(self, max_records: int = LCQR_CAPACITY) -> int:
        """Drain up to ``max_records`` records, inject what became contiguous; returns the records taken."""
        with self._lock:
            if self._error is not None:
                raise self._error
            n = delta = 0
            try:
                while n < max_records:
                    rec = self.ring.try_pop()
                    if rec is None:
                        break
                    n += 1
                    delta += self.seq.push(*rec[:5])
                    if len(rec) > 5 and rec[5]:
                        self.max_lag_ns = max(self.max_lag_ns, time.time_ns() - int(rec[5]))
            except AckProtocolError as e:
                self._error = e
                self.counter.inject(delta)  # what was contiguous before the bad record is true
                logger.error(f"[ack-bridge] STOPPED: {e}; open {self.seq.snapshot()}; no more acks will be injected")
                raise
            self.counter.inject(delta)
            if self.seq.retired > self._logged_retired:  # one line per pump that retired chunks (T4: did acks flow?)
                logger.info(
                    f"[ack-bridge] {self.seq.retired - self._logged_retired} chunk(s) retired ({self.seq.retired} "
                    f"total, {self.counter.injected} acks, {self.seq.open_chunks} open), worst lag so far "
                    f"{self.max_lag_ns / 1e6:.2f} ms"
                )
                self._logged_retired = self.seq.retired
            return n

    def flush(self, records: int, timeout_s: float | None = None) -> float:
        """Pump on the CALLER's thread until ``records`` records (the shim's sink count) have been taken from the ring and
        no chunk is open, i.e. every ack the runner has produced is in the counter; returns the seconds it waited.

        The shim calls it after each chunk's acks, BEFORE the runner reads the next chunk. That read (THEIR
        prefill_runner._socket_next -> _decode_metadata -> ttnn.to_torch) blocks inside ttnn WITH the GIL held until
        tt-d-gen pushes the next chunk, so the daemon thread cannot run while the runner waits -- and tt-d-gen may not push
        until this chunk's acks are in: a deadlock (DS41F-0183, T5 AgentX C20 2026-12-03: after two EMPTY chunks back to
        back at 08:44:57 the second's 40 records sat in the scheduler ring for 77 min, enqueue 40320 / dequeue 40280, the
        counter at 40280; py-spy: MainThread active+gil in to_torch, dnij-ack-bridge waiting for the GIL after its sleep).
        The router that forwards the records is a C++ thread, so they arrive while the caller holds the GIL.

        A timeout is a failed chunk, never a successful flush. Late genuine records can still drain."""
        t0 = time.monotonic()
        deadline = t0 + (self.stall_warn_s if timeout_s is None else float(timeout_s))
        while True:
            self.check()
            try:
                self.pump()
            except AckProtocolError:
                self.check()  # the runner's RuntimeError
                raise
            # The daemon can advance the sequencer BEFORE injecting the corresponding counter delta.
            # Observe completion under the same lock as injection.
            with self._lock:
                self.check()
                if self.seq.records >= records and not self.seq.open_chunks:
                    return time.monotonic() - t0
                if time.monotonic() >= deadline:
                    raise TimeoutError(
                        f"ack bridge flush: {self.seq.records} of {records} records; "
                        f"open {self.seq.snapshot()}, ring (enqueue, dequeue) {self.ring.positions()}"
                    )
            time.sleep(self.flush_poll_s)

    def _watch_stall(self) -> None:
        if not self.seq.open_chunks or time.monotonic() - self.seq.last_progress < self.stall_warn_s:
            return
        head = self.seq._open[0]
        if self._stall_logged_for is not head:
            self._stall_logged_for = head
            logger.warning(
                f"[ack-bridge] no ack for {time.monotonic() - self.seq.last_progress:.0f} s; head chunk {head.key} "
                f"{self.seq.head_acked}/{self.seq.layers} acked, open {self.seq.snapshot()} (a lost record holds every "
                "later chunk, as our reorder buffer would)"
            )

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                if not self.pump():
                    self._watch_stall()
                    time.sleep(self.poll_s)
        except BaseException as e:  # surfaced by check() / stop()
            if self._error is None:
                self._error = e
                logger.error(f"[ack-bridge] thread failed: {e!r}")

    def start(self) -> "AckBridge":
        self._thread = threading.Thread(target=self._run, name="dnij-ack-bridge", daemon=True)
        self._thread.start()
        logger.info(
            f"[ack-bridge] up: {self.ring.name} ({self.seq.layers} completions a chunk) -> counter {self.counter.name}"
        )
        return self

    def check(self) -> None:
        """Re-raise a bridge failure in the caller (the shim calls it after every chunk's acks)."""
        if self._error is not None:
            raise RuntimeError(f"dnij ack bridge failed: {self._error}") from self._error
        if self._thread is not None and not self._thread.is_alive() and not self._stop.is_set():
            raise RuntimeError("dnij ack bridge thread is not running")

    def stats(self) -> dict:
        return dict(
            records=self.seq.records,
            acks=self.counter.injected,
            chunks_retired=self.seq.retired,
            open_chunks=self.seq.open_chunks,
            head_acked=self.seq.head_acked,
            max_lag_ms=round(self.max_lag_ns / 1e6, 3),
        )

    def stop(self, timeout_s: float = 10.0) -> dict:
        """Join the thread, drain what is left (the router's teardown flush), then unlink the counter. Idempotent."""
        if self._stopped:
            return self.stats()
        self._stopped = True
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout_s)
        try:
            if self._error is None:
                while self.pump():
                    pass
        except AckProtocolError:
            pass
        finally:
            st = self.stats()
            if st["open_chunks"]:
                logger.warning(f"[ack-bridge] stopping with open chunks {self.seq.snapshot()}")
            self.counter.shutdown()
            self.ring.shutdown()
            logger.info(f"[ack-bridge] stopped: {st}" + (f"; FAILED: {self._error}" if self._error else ""))
        return st


def enabled() -> bool:
    return os.environ.get(ENV_ENABLE, "0") == "1"


def start_from_env(layers_per_chunk: int, *, service_id: str | None = None) -> AckBridge:
    """The serving wiring: THEIR scheduler ring of ``PREFILL_H2D_SERVICE_ID`` -> OUR counter of the same id. Refuses a ring
    whose completions_per_chunk is not tt-d-gen's layers_per_chunk (the runner passes its contract layers, 40)."""
    from models.demos.common.prefill.runners.layer_completion_ring_reader import scheduler_shm_name

    svc = service_id or os.environ.get("PREFILL_H2D_SERVICE_ID", "ds_prefill")
    if int(os.environ.get("PREFILL_MASTER_RANK", "0")) != 0:
        raise ValueError("dnij ack bridge: single rank only, PREFILL_MASTER_RANK must be 0 (rank 0 owns the ring)")
    ring_name = os.environ.get(ENV_RING) or scheduler_shm_name(svc)
    ctr_name = os.environ.get(ENV_COUNTER) or counter_name(svc)
    ring = LcqrRing.connect(ring_name, timeout_s=float(os.environ.get(ENV_CONNECT_S, "30")))
    enq, deq = ring.positions()
    if enq or deq:
        logger.warning(f"[ack-bridge] {ring_name} already moved (enqueue {enq}, dequeue {deq}) before the bridge")
    cpc = ring.completions_per_chunk
    if cpc != int(layers_per_chunk):
        ring.shutdown()
        raise ValueError(
            f"dnij ack bridge: {ring_name} publishes {cpc} completions a chunk, tt-d-gen retires a chunk after "
            f"{layers_per_chunk} acks (runtime.layers_per_chunk)"
        )
    try:
        counter = AckCounter.create(ctr_name)
    except BaseException:
        ring.shutdown()
        raise
    return AckBridge(ring, counter, layers_per_chunk).start()
