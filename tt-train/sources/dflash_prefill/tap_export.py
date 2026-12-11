"""DFlash 2 raw tap export from GLM-5.3's traced prefill: ``PREFILL_DFLASH_TAPS=<layer ids>``.

Device side: each listed layer this stage runs hands its final residual output (the post-FFN ``x`` that
``on_layer_hidden`` sees, the next layer's input) to the export inside the captured forward. Each tap is converted to
bf16 ROW_MAJOR as its layer finishes; after the last layer the taps are concatenated to ``[1, n_taps, chunk, hidden]``
and one ``outbound_socket_service_sync`` hands them, with the chunk's 12 B ``(slot, pos_start, pos_end)`` record, to
this stage's payload-mode ``D2HStreamService``. Rows stay SP-sharded and the hidden TP-sharded as the model holds them.

Host side, in the same process: a pump thread reads each transfer once its replay has finished, keeps the chunk's real
rows (``pos < pos_end``, in position order) and sends them to the drafter host (``dflash_taps.frames``). The thread
waits for the replay with ``ttnn.event_synchronize``, which releases the GIL, so the read that follows finds its data
already landed and holds the GIL only for the copy; it never reads a transfer whose replay is not yet enqueued, or it
would hold the GIL that the runner needs to enqueue it.

The read fills a preallocated per-chip host tensor (``read_from_tensor``) and places each chip's piece by its mesh
coordinate, as blaze's ``D2HShardStream`` does; the service's composed read (``read_from_tensor_bytes``) goes through
ttnn's host composer, which takes about a second per 94 MB chunk and holds the GIL throughout. A stage's mesh is on
one host: on a multi-host mesh, ``get_device_tensors`` on a host tensor is a collective.

Flow control: before each replay the runtime waits until at most ``fifo_transfers - 1`` transfers are unread, so a
send never lands on a full FIFO. A sink that stops reading blocks the pump's ``sendall``, the pump stops draining, and
the next replay waits: back-pressure from the trainer reaches the prefill.

Settings (environment, read when the trace is captured):

==========================================  =========================================================================
``PREFILL_DFLASH_TAPS``                     Tap layer ids (comma-separated); unset disables the export.
``PREFILL_DFLASH_TAPS_SEND_TO``             ``host:port`` of the drafter host's ``prefill_sink``.
``PREFILL_DFLASH_TAPS_CHECKSUM``            ``1``: crc32 every frame.
``PREFILL_DFLASH_TAPS_SEQUENCE_LOG``        The producer's ``PREFILL_PRODUCER_SEQUENCE_LOG``: stamp every frame
                                            with the training sequence its request prefills.
``PREFILL_DFLASH_TAPS_DUMP_DIR``            Also save each chunk's real rows as ``stage<k>/s<slot>_<start>_<end>.npy``
                                            (the first request on each slot), or with ``..._SEQUENCE_LOG`` as
                                            ``stage<k>/q<seq_id>_<start>_<end>.npy`` (every request).
``PREFILL_DFLASH_TAPS_DUMP_SPEC``           JSON ``{slot: length}``: dump only these slots, chunks ending by length.
``PREFILL_DFLASH_TAPS_FIFO_TRANSFERS``      Transfers the D2H FIFO holds (default 2).
``PREFILL_DFLASH_TAPS_GATE_TIMEOUT_S``      How long a replay waits for the pump (default 600 s).
``PREFILL_DFLASH_TAPS_WORKER_GRID``         The D2H service's worker cores, ``XxY`` (default ``1x1``).
``PREFILL_DFLASH_TAPS_LOG_EVERY``           Log a rate summary every this many chunks (default 64).
==========================================  =========================================================================
"""

from __future__ import annotations

import collections
import json
import os
import threading
import time
from typing import Optional

import numpy as np
import torch
from loguru import logger

import ttnn
from dflash_taps.frames import NO_SEQ, TapSender
from models.demos.common.prefill.chunk_layout import rotated_chunk_positions

from .sequences import RequestStamper, SequenceLog

TAPS_ENV = "PREFILL_DFLASH_TAPS"
METADATA_BYTES = 12  # (slot_id, actual_start, actual_end) uint32


def requested_tap_layers() -> tuple:
    spec = os.environ.get(TAPS_ENV, "").strip()
    return tuple(sorted({int(x) for x in spec.split(",") if x.strip()})) if spec else ()


class DFlashTapExport:
    """One stage's tap service, the in-trace hook that fills it, the gate before each replay and the pump that drains
    it."""

    def __init__(self, mesh_device, *, layers: tuple, stage: int, chunk_size: int, hidden_size: int, sp_axis: int):
        assert layers, "DFlashTapExport needs at least one tap layer"
        env = os.environ.get
        self.mesh_device, self.layers, self.stage = mesh_device, tuple(layers), stage
        self.chunk, self.hidden = chunk_size, hidden_size
        self.fifo_transfers = int(env("PREFILL_DFLASH_TAPS_FIFO_TRANSFERS", "2"))
        self.gate_timeout_s = float(env("PREFILL_DFLASH_TAPS_GATE_TIMEOUT_S", "600"))
        self.log_every = int(env("PREFILL_DFLASH_TAPS_LOG_EVERY", "64"))
        rows, cols = mesh_device.shape[0], mesh_device.shape[1]
        self.sp = (rows, cols)[sp_axis]
        tp = (rows, cols)[1 - sp_axis]
        assert (
            chunk_size % self.sp == 0 and hidden_size % tp == 0
        ), f"chunk {chunk_size} over SP {self.sp} and hidden {hidden_size} over TP {tp} must divide evenly"
        n = len(self.layers)
        spec = ttnn.TensorSpec(
            shape=ttnn.Shape([1, n, chunk_size, hidden_size]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            buffer_type=ttnn.BufferType.DRAM,
        )
        placements = [None, None]
        placements[sp_axis], placements[1 - sp_axis] = ttnn.PlacementShard(2), ttnn.PlacementShard(3)
        # The service takes ownership of the mapper it is given, so each use builds its own.
        mapper = lambda: ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig(placements=placements))
        row_bytes = (hidden_size // tp) * 2
        per_chip = n * (chunk_size // self.sp) * row_bytes
        page = 32 * row_bytes  # a socket page of whole rows that divides a chip's payload
        while per_chip % page:
            page //= 2
        gx, gy = (int(v) for v in env("PREFILL_DFLASH_TAPS_WORKER_GRID", "1x1").split("x"))
        self.service = ttnn.D2HStreamService(
            mesh_device=mesh_device,
            global_spec=spec,
            fifo_size_bytes=self.fifo_transfers * per_chip,
            max_socket_page_size_bytes=page,
            mapper=mapper(),
            worker_cores=ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1)),
            metadata_size_bytes=METADATA_BYTES,
        )
        self.payload_bytes = n * chunk_size * hidden_size * 2
        # The per-chip read target, reused for every transfer, and where each chip's piece goes in [n, chunk, hidden].
        # One host shard per chip in the service's per-shard spec, allocated by ttnn.
        self.host = ttnn.allocate_tensor_on_host(self.service.get_per_shard_spec(), mesh_device)
        rows_per_chip, cols_per_chip = chunk_size // self.sp, hidden_size // tp
        self.pieces = []
        for i in range(rows * cols):
            r, c = divmod(i, cols)
            s, t = ((r, c)[sp_axis], (r, c)[1 - sp_axis])
            self.pieces.append(
                (slice(s * rows_per_chip, (s + 1) * rows_per_chip), slice(t * cols_per_chip, (t + 1) * cols_per_chip))
            )
        self._check_pieces(mapper(), tp)
        # Transfers enqueued (warm-up forwards and replays) and read; each issued transfer carries the event the pump
        # waits on before reading it.
        self.cv = threading.Condition()
        self.issued: collections.deque = collections.deque()
        self.n_issued = self.n_read = self.warmup = 0
        self.replays, self.gate_wait_s = 0, 0.0
        self.error: Optional[BaseException] = None
        self.stopping = False
        self.pump: Optional[threading.Thread] = None
        logger.info(
            f"[dflash-taps] stage {stage} layers {self.layers}: [1, {n}, {chunk_size}, {hidden_size}] bf16, SP={self.sp} "
            f"on mesh axis {sp_axis}, TP={tp}; {per_chip} B/chip per chunk, page {page} B, FIFO {self.fifo_transfers} "
            f"transfers, workers {gx}x{gy}"
        )

    @classmethod
    def from_env(cls, runtime, stage: int) -> Optional["DFlashTapExport"]:
        """The export for the tap layers this runtime runs, or None if ``PREFILL_DFLASH_TAPS`` is unset or names none
        of them."""
        requested = requested_tap_layers()
        if not requested:
            return None
        n_layers = runtime.hf_config.num_hidden_layers
        assert all(0 <= t < n_layers for t in requested), f"{TAPS_ENV}={requested}: layers must be in [0, {n_layers})"
        cfg = runtime.config
        first, end = cfg.first_layer_idx, cfg.first_layer_idx + cfg.num_layers
        if cfg.kv_only_last_layer and cfg.is_last_rank:
            end -= 1  # a kv-only last layer produces no output residual
        owned = tuple(t for t in requested if first <= runtime._dflash_tap_layer(t) < end)
        if not owned:
            logger.info(f"[dflash-taps] stage {stage} runs layers [{first}, {end}): none of {requested}")
            return None
        return cls(
            runtime.mesh_device,
            layers=owned,
            stage=stage,
            chunk_size=cfg.chunk_size,
            hidden_size=runtime.hf_config.hidden_size,
            sp_axis=cfg.sp_axis,
        )

    # ---- device side (inside the forward) ----
    def hook(self, inner):
        """An ``on_layer_hidden`` that also stages this stage's taps; returns (hook, staged list)."""
        owned, staged = set(self.layers), []

        def on_layer_hidden(global_idx: int, h: ttnn.Tensor) -> None:
            if inner is not None:
                inner(global_idx, h)
            if global_idx not in owned:
                return
            src = h if h.dtype == ttnn.bfloat16 else ttnn.typecast(h, ttnn.bfloat16)
            staged.append(ttnn.to_layout(src, ttnn.ROW_MAJOR_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG))
            if src is not h:
                ttnn.deallocate(src)

        return on_layer_hidden, staged

    def send(self, staged: list, metadata_msg: ttnn.Tensor) -> None:
        assert len(staged) == len(
            self.layers
        ), f"[dflash-taps] {len(staged)} taps fired for layers {self.layers}: a tap layer did not run its post-FFN hook"
        payload = staged[0] if len(staged) == 1 else ttnn.concat(staged, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(
            self.service, input=payload, metadata=metadata_msg
        )
        if payload is not staged[0]:
            ttnn.deallocate(payload)
        for t in staged:
            ttnn.deallocate(t)

    # ---- host side ----
    def issued_one(self, *, warmup: bool) -> None:
        """A transfer was just enqueued (a warm-up forward, or a replay): record an event after it for the pump."""
        event = ttnn.record_event(self.mesh_device)
        with self.cv:
            self.issued.append(event)
            self.n_issued += 1
            self.warmup += int(warmup)
            self.cv.notify_all()

    def gate(self) -> None:
        """Before a replay: start the pump (first replay), then wait until the FIFO has room for one more transfer."""
        if self.pump is None:
            self.pump = threading.Thread(target=self._pump, name=f"dflash-taps-stage{self.stage}", daemon=True)
            self.pump.start()
        t0 = time.perf_counter()
        with self.cv:
            while self.n_issued - self.n_read >= self.fifo_transfers and self.error is None:
                if not self.cv.wait(timeout=max(0.0, self.gate_timeout_s - (time.perf_counter() - t0))):
                    raise RuntimeError(
                        f"[dflash-taps] stage {self.stage}: {self.n_issued - self.n_read} transfers unread after "
                        f"{self.gate_timeout_s:.0f} s (the drafter host is not draining)"
                    )
            if self.error is not None:
                raise RuntimeError(f"[dflash-taps] stage {self.stage}: the tap pump failed") from self.error
        self.gate_wait_s += time.perf_counter() - t0
        self.replays += 1
        if self.replays % 20 == 0:
            logger.info(
                f"[dflash-taps] stage {self.stage}: {self.replays} replays, gate wait {self.gate_wait_s:.2f} s total"
            )

    def close(self) -> None:
        """After the last replay: let the pump read and send every transfer still in flight, wait for it, and raise
        what it raised. Must run before the mesh closes."""
        with self.cv:
            self.stopping = True
            self.cv.notify_all()
            unread = self.n_issued > self.n_read
        if self.pump is None and unread:  # no replay ran: the warm-up transfers are still in the stream
            self.pump = threading.Thread(target=self._pump, name=f"dflash-taps-stage{self.stage}", daemon=True)
            self.pump.start()
        if self.pump is not None:
            self.pump.join(timeout=self.gate_timeout_s)
            if self.pump.is_alive():
                raise RuntimeError(
                    f"[dflash-taps] stage {self.stage}: {self.n_issued - self.n_read} transfers still unread "
                    f"{self.gate_timeout_s:.0f} s after the last replay"
                )
        if self.error is not None:
            raise RuntimeError(f"[dflash-taps] stage {self.stage}: the tap pump failed") from self.error
        logger.info(
            f"[dflash-taps] stage {self.stage}: closed after {self.replays} replays, {self.n_read} transfers read"
        )

    def _pump(self) -> None:
        try:
            self._drain()
        except BaseException as e:  # raised in the runner by the next gate() or by close()
            logger.exception(f"[dflash-taps] stage {self.stage}: pump failed")
            with self.cv:
                self.error = e
                self.cv.notify_all()

    def _drain(self) -> None:
        env = os.environ.get
        dest = env("PREFILL_DFLASH_TAPS_SEND_TO", "").strip()
        sender = TapSender(dest, self.stage, env("PREFILL_DFLASH_TAPS_CHECKSUM", "") == "1") if dest else None
        seqlog_path = env("PREFILL_DFLASH_TAPS_SEQUENCE_LOG", "").strip()
        stamper = RequestStamper(SequenceLog(seqlog_path, self.gate_timeout_s)) if seqlog_path else None
        dump_dir = env("PREFILL_DFLASH_TAPS_DUMP_DIR", "").strip()
        dump_spec = env("PREFILL_DFLASH_TAPS_DUMP_SPEC", "").strip()
        spec = {int(k): int(v) for k, v in json.load(open(dump_spec)).items()} if dump_spec else None
        if dump_dir:
            dump_dir = os.path.join(dump_dir, f"stage{self.stage}")
            os.makedirs(dump_dir, exist_ok=True)
            with open(os.path.join(dump_dir, "layers.json"), "w") as f:
                json.dump({"layers": list(self.layers), "chunk_size": self.chunk, "hidden_size": self.hidden}, f)
        positions_of, dumping, dumped = {}, set(), set()  # slots whose first request is being dumped / was dumped
        n = real_tokens = 0
        read_s = post_s = 0.0
        t_first = None
        while True:
            with self.cv:
                while not self.issued and not self.stopping:
                    self.cv.wait()
                if not self.issued:
                    break
                event = self.issued.popleft()
            ttnn.event_synchronize(event)  # releases the GIL until this transfer's replay is done
            t0 = time.perf_counter()
            meta = self.service.read_from_tensor(self.host)
            taps = self._stitch()
            t1 = time.perf_counter()
            with self.cv:
                self.n_read += 1
                k, warm = self.n_read, self.warmup
                self.cv.notify_all()
            slot, start, end = (int(v) for v in np.frombuffer(meta, np.uint32)[:3])
            if k <= warm:
                logger.info(f"[dflash-taps] stage {self.stage}: dropped warm-up transfer {k} ({slot}, {start}, {end})")
                continue
            if start not in positions_of:
                pos = np.asarray(rotated_chunk_positions(start, self.sp, self.chunk // self.sp)).reshape(-1)
                positions_of[start] = (pos, np.argsort(pos, kind="stable"))
            pos, order = positions_of[start]
            order = order[pos[order] < end]
            assert np.array_equal(pos[order], np.arange(start, end)), f"chunk [{start}, {end}) rows are not contiguous"
            rows = taps[:, order]
            seq_id, seq_len = stamper.stamp(slot, start, end) if stamper is not None else (NO_SEQ, 0)
            if dump_dir and stamper is not None:  # every request, by its sequence (dflash_taps.heldout --prefill-dump)
                if seq_id != NO_SEQ:
                    name = f"q{seq_id}_{start}_{end}.npy"  # written whole or not at all: a killed run leaves no part
                    np.save(os.path.join(dump_dir, "." + name), rows)
                    os.replace(os.path.join(dump_dir, "." + name), os.path.join(dump_dir, name))
            # Without sequences only the first request on each slot is dumped: a later one would overwrite its files.
            elif start == 0 and slot in dumping:
                dumping.discard(slot)
                dumped.add(slot)
            if (
                dump_dir
                and stamper is None
                and slot not in dumped
                and (spec is None or (slot in spec and end <= spec[slot]))
            ):
                dumping.add(slot)
                np.save(os.path.join(dump_dir, f"s{slot}_{start}_{end}.npy"), rows)
            if sender is not None:
                sender.send(slot, start, end, rows, seq_id=seq_id, seq_len=seq_len)
            t2 = time.perf_counter()
            n += 1
            real_tokens += end - start
            read_s += t1 - t0
            post_s += t2 - t1
            t_first = t_first or t0
            if n % self.log_every == 0:
                wall = t2 - t_first
                logger.info(
                    f"[dflash-taps] stage {self.stage}: {n} chunks, read {read_s / n * 1e3:.1f} ms/chunk "
                    f"({self.payload_bytes / max(read_s / n, 1e-9) / 1e9:.2f} GB/s), select+send {post_s / n * 1e3:.1f} "
                    f"ms/chunk, {real_tokens} real tokens in {wall:.1f} s"
                    + (f"; sent {sender.bytes / 1e9:.2f} GB, sendall {sender.send_s:.1f} s" if sender else "")
                )
        if sender is not None:
            sender.close()

    def _stitch(self) -> np.ndarray:
        """This transfer as ``[n_taps, chunk, hidden]`` bf16 bits, from the per-chip pieces in ``self.host``
        (``get_device_tensors`` order: row-major mesh coordinates)."""
        out = np.empty((len(self.layers), self.chunk, self.hidden), np.uint16)
        shards = ttnn.get_device_tensors(self.host)
        assert len(shards) == len(self.pieces), f"{len(shards)} host shards for a {len(self.pieces)}-chip mesh"
        for shard, (rows, cols) in zip(shards, self.pieces):
            out[:, rows, cols] = ttnn.to_torch(shard).view(torch.int16).numpy()[0].view(np.uint16)
        return out

    def _check_pieces(self, mapper, tp: int) -> None:
        """The chip-to-piece table matches the mapper: distribute a small iota made of [sp, tp] blocks of 2x2 values
        and check that each chip's shard holds the block the table gives it."""
        rows, cols = 2 * self.sp, 2 * tp
        values = [float(v) for v in range(rows * cols)]
        iota = ttnn.Tensor(values, [1, 1, rows, cols], ttnn.float32, ttnn.ROW_MAJOR_LAYOUT)
        want = np.arange(rows * cols, dtype=np.float32).reshape(rows, cols)
        shards = ttnn.get_device_tensors(ttnn.distribute_tensor(iota, mapper))
        if len(shards) != len(self.pieces):
            raise RuntimeError(f"[dflash-taps] the mapper gives {len(shards)} shards for {len(self.pieces)} pieces")
        for i, (shard, (r, c)) in enumerate(zip(shards, self.pieces)):
            br, bc = 2 * (r.start // (r.stop - r.start)), 2 * (c.start // (c.stop - c.start))
            got = ttnn.to_torch(shard).float().numpy().reshape(2, 2)
            if not np.array_equal(got, want[br : br + 2, bc : bc + 2]):
                raise RuntimeError(f"[dflash-taps] chip {i}: the mapper's block is not the one the piece table gives")
        logger.info(
            f"[dflash-taps] stage {self.stage}: per-chip read into {len(shards)} host shards; piece table checked"
        )
