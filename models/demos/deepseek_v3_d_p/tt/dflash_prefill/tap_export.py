# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.
# SPDX-License-Identifier: Apache-2.0

"""DFlash 2 raw tap export from a traced prefill: PREFILL_DFLASH_TAPS=<layer ids>.

Each listed layer that this rank runs sends its final residual output (the post-FFN ``x`` that ``on_layer_hidden``
sees, which is also the next layer's input) to the host, bf16, for the whole chunk. Inside the captured forward each
tap is converted to ROW_MAJOR as its layer finishes; after the last layer the taps are concatenated to
``[1, n_taps, chunk, hidden]`` and one ``outbound_socket_service_sync`` hands them, with the chunk's 12 B
``(slot, pos_start, pos_end)`` record, to one payload-mode ``D2HStreamService`` per stage. Rows are SP-sharded and the
hidden TP-sharded exactly as the model holds them. The transfer always carries the full chunk; the reader keeps the
real rows (``pos < pos_end``, placed with ``chunk_layout.rotated_chunk_positions``) and drops the padding.

The service is exported as ``<PREFILL_DFLASH_TAPS_SERVICE_PREFIX>stage<k>`` with a JSON sidecar of the same name in
/dev/shm (layers, shape, sharding, warm-up transfer count). A reader process attaches with
``D2HStreamService.connect`` and drains with ``read_into`` (``tap_reader.py``).

Flow control (TapGate): before each replay the runtime waits until the reader has drained all but
``fifo_transfers - 1`` of the transfers issued so far, read from the reader's /dev/shm counter
``<service>.done``, so a send never lands on a full FIFO.
"""

from __future__ import annotations

import json
import os
import time
from typing import Optional

import numpy as np
from loguru import logger

import ttnn

TAPS_ENV = "PREFILL_DFLASH_TAPS"
METADATA_BYTES = 12  # (slot_id, actual_start, actual_end) uint32


def requested_tap_layers() -> tuple:
    spec = os.environ.get(TAPS_ENV, "").strip()
    return tuple(sorted({int(x) for x in spec.split(",") if x.strip()})) if spec else ()


def _unlink(path: str) -> None:
    try:
        os.remove(path)
    except FileNotFoundError:
        pass


class DFlashTapExport:
    """One stage's tap service, the in-trace hook that fills it, and the host-side TapGate."""

    def __init__(
        self,
        mesh_device,
        *,
        layers: tuple,
        chunk_size: int,
        hidden_size: int,
        sp_axis: int,
        service_id: str,
        fifo_transfers: int,
        worker_grid: tuple,
        gate_timeout_s: float,
    ):
        assert layers, "DFlashTapExport needs at least one tap layer"
        self.mesh_device = mesh_device
        self.layers = tuple(layers)
        self.chunk_size = chunk_size
        self.hidden_size = hidden_size
        self.sp_axis = sp_axis
        self.service_id = service_id
        self.fifo_transfers = fifo_transfers
        self.gate_timeout_s = gate_timeout_s
        mesh_shape = (mesh_device.shape[0], mesh_device.shape[1])
        self.sp = mesh_shape[sp_axis]
        self.tp = mesh_shape[1 - sp_axis]
        n = len(self.layers)
        spec = ttnn.TensorSpec(
            shape=ttnn.Shape([1, n, chunk_size, hidden_size]),
            dtype=ttnn.bfloat16,
            layout=ttnn.ROW_MAJOR_LAYOUT,
            buffer_type=ttnn.BufferType.DRAM,
        )
        placements = [None, None]
        placements[sp_axis], placements[1 - sp_axis] = ttnn.PlacementShard(2), ttnn.PlacementShard(3)
        mapper = ttnn.create_mesh_mapper(mesh_device, ttnn.MeshMapperConfig(placements=placements))
        row_bytes = (hidden_size // self.tp) * 2
        per_chip = n * (chunk_size // self.sp) * row_bytes
        # A socket page of whole rows that divides a chip's payload: 32 rows, halved until it does.
        page = 32 * row_bytes
        while per_chip % page:
            page //= 2
        fifo = fifo_transfers * per_chip
        self.per_chip_bytes = per_chip
        gx, gy = worker_grid
        workers = ttnn.CoreRange(ttnn.CoreCoord(0, 0), ttnn.CoreCoord(gx - 1, gy - 1))
        self.service = ttnn.D2HStreamService(
            mesh_device=mesh_device,
            global_spec=spec,
            fifo_size_bytes=fifo,
            max_socket_page_size_bytes=page,
            mapper=mapper,
            worker_cores=workers,
            metadata_size_bytes=METADATA_BYTES,
        )
        self.done_path = f"/dev/shm/{service_id}.done"
        self.sidecar_path = f"/dev/shm/{service_id}.json"
        _unlink(self.done_path)
        _unlink(self.sidecar_path)
        self.descriptor_path = self.service.export_descriptor(service_id)
        # The chips this process drives (all of them, except on a mesh several hosts share): the service covers only
        # these, and the reader on this host gets only their shards.
        rows, cols = mesh_shape
        try:
            view = mesh_device.get_view()
            self.local_coords = [
                [r, c] for r in range(rows) for c in range(cols) if view.is_local(ttnn.MeshCoordinate(r, c))
            ]
        except (AttributeError, TypeError):
            self.local_coords = [[r, c] for r in range(rows) for c in range(cols)]
        # Transfers sent outside a replay (the capture's warm forward): the reader drops this many first.
        self.warmup_transfers = 0
        self.replays = 0
        self.gate_wait_s = 0.0
        self._done = None
        self._sidecar_written = False
        logger.info(
            f"[dflash-taps] layers {self.layers} -> D2H service {service_id} ({self.descriptor_path}): "
            f"[1, {n}, {chunk_size}, {hidden_size}] bf16 ROW_MAJOR, SP={self.sp} on mesh axis {sp_axis}, TP={self.tp}; "
            f"{per_chip} B/chip per chunk, page {page} B, FIFO {fifo_transfers} transfers, workers {gx}x{gy}"
        )

    @classmethod
    def from_env(cls, runtime, mesh_device, *, stage: int) -> Optional["DFlashTapExport"]:
        """Build the export for the tap layers this runtime runs, or None if PREFILL_DFLASH_TAPS is unset or names
        none of them."""
        requested = requested_tap_layers()
        if not requested:
            return None
        cfg = runtime.config
        first, end = cfg.first_layer_idx, cfg.first_layer_idx + cfg.num_layers
        if cfg.kv_only_last_layer and cfg.is_last_rank:
            end -= 1  # a kv-only last layer produces no output residual
        tap_layer = getattr(runtime, "_dflash_tap_layer", lambda idx: idx)
        owned = tuple(t for t in requested if first <= tap_layer(t) < end)
        assert all(
            0 <= t < runtime.hf_config.num_hidden_layers for t in requested
        ), f"{TAPS_ENV}={requested}: layers must be in [0, {runtime.hf_config.num_hidden_layers})"
        if not owned:
            logger.info(f"[dflash-taps] stage {stage} runs layers [{first}, {end}): none of {requested}")
            return None
        grid = tuple(int(v) for v in os.environ.get("PREFILL_DFLASH_TAPS_WORKER_GRID", "1x1").split("x"))
        return cls(
            mesh_device,
            layers=owned,
            chunk_size=cfg.chunk_size,
            hidden_size=runtime.hf_config.hidden_size,
            sp_axis=cfg.sp_axis,
            service_id=f"{os.environ.get('PREFILL_DFLASH_TAPS_SERVICE_PREFIX', 'dflash_taps_')}stage{stage}",
            fifo_transfers=int(os.environ.get("PREFILL_DFLASH_TAPS_FIFO_TRANSFERS", "2")),
            worker_grid=grid,
            gate_timeout_s=float(os.environ.get("PREFILL_DFLASH_TAPS_GATE_TIMEOUT_S", "600")),
        )

    # ---- device side (runs inside the captured forward) ----
    def hook(self, inner):
        """An on_layer_hidden that also stages this stage's taps; returns (hook, staged list)."""
        owned = set(self.layers)
        staged = []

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

    def send(self, staged: list, metadata_msg: ttnn.Tensor, *, warmup: bool) -> None:
        assert len(staged) == len(self.layers), (
            f"[dflash-taps] {len(staged)} taps fired for layers {self.layers}: a tap layer did not run its "
            "post-FFN hook (kv-only, or not on this rank)"
        )
        payload = staged[0] if len(staged) == 1 else ttnn.concat(staged, dim=1, memory_config=ttnn.DRAM_MEMORY_CONFIG)
        ttnn.experimental.deepseek_prefill.outbound_socket_service_sync(
            self.service, input=payload, metadata=metadata_msg
        )
        if payload is not staged[0]:
            ttnn.deallocate(payload)
        for t in staged:
            ttnn.deallocate(t)
        if warmup:
            self.warmup_transfers += 1

    # ---- host side ----
    def _write_sidecar(self) -> None:
        info = {
            "service_id": self.service_id,
            "layers": list(self.layers),
            "chunk_size": self.chunk_size,
            "hidden_size": self.hidden_size,
            "sp": self.sp,
            "tp": self.tp,
            "sp_axis": self.sp_axis,
            "local_coords": self.local_coords,
            "warmup_transfers": self.warmup_transfers,
            "fifo_transfers": self.fifo_transfers,
            "done_path": self.done_path,
        }
        tmp = self.sidecar_path + ".tmp"
        with open(tmp, "w") as f:
            json.dump(info, f)
        os.replace(tmp, self.sidecar_path)
        self._sidecar_written = True
        logger.info(f"[dflash-taps] sidecar {self.sidecar_path}: {info}")

    def gate(self) -> None:
        """Before a replay: publish the sidecar (first replay), then wait until all prior transfers have been
        drained so the shared backing tensor and metadata slot are never overwritten while in flight."""
        if not self._sidecar_written:
            self._write_sidecar()
        need = self.warmup_transfers + self.replays
        t0 = time.perf_counter()
        while need > 0:
            if self._done is None and os.path.exists(self.done_path):
                self._done = np.memmap(self.done_path, dtype=np.int64, mode="r", shape=(1,))
            if self._done is not None and int(self._done[0]) >= need:
                break
            if time.perf_counter() - t0 > self.gate_timeout_s:
                raise RuntimeError(
                    f"[dflash-taps] TapGate: the reader of {self.service_id} drained fewer than {need} transfers in "
                    f"{self.gate_timeout_s:.0f} s (is tap_reader.py running?)"
                )
            time.sleep(0.0002)
        self.gate_wait_s += time.perf_counter() - t0
        self.replays += 1
        if self.replays % 20 == 0:
            logger.info(f"[dflash-taps] {self.replays} replays, TapGate wait {self.gate_wait_s:.2f} s total")
