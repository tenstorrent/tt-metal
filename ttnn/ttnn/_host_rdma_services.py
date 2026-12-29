# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""tt-fabric's host RDMA service on every chip a runner holds (tt_metal/fabric/host_rdma), for a KV manager to post
device-to-device writes into.

Off unless TT_METAL_HOST_RDMA_MAP_DIR is set. On, it needs TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 (so the fabric builds its
host_rdma channel) and DRAM programmable cores (Blackhole). It launches one service per local chip and writes the
"chips" half of the KV manager's KV_MANAGER_FABRIC_RDMA_MAP to <dir>/fabric_rdma.<host>[.r<rank>].json. Construct right
after the mesh opens and before the model allocates; leave (or stop()) before the mesh closes, once every KV manager
posting into the services has stopped. Each rank starts the services on its own chips, with no collective call on
the mesh. Use a fresh map directory for each run. A service will not overwrite an existing map.

Each service owns its chip's completion counters: one row per source-domain slot, one 32-bit counter per flow, at the
same core and address on every chip (the map's "completions" block). TT_METAL_HOST_RDMA_DOMAIN (default 0) names the
fabric domain the runner's chips are in; writes from that domain count in slot "own_slot".

    with HostRdmaServices(mesh_device, rank=rank):
        ...

Internal: this module wraps tt_metal's internal host_rdma_services API and may change without deprecation, like it.
"""

from __future__ import annotations

import atexit
import json
import os
import socket
import tempfile
from pathlib import Path
from typing import Optional

MAP_DIR_ENV = "TT_METAL_HOST_RDMA_MAP_DIR"
FABRIC_HOST_RDMA_ENV = "TT_METAL_ENABLE_FABRIC_HOST_RDMA"
DOMAIN_ENV = "TT_METAL_HOST_RDMA_DOMAIN"


def map_file_name(host: str, rank: Optional[int]) -> str:
    return f"fabric_rdma.{host}.json" if rank is None else f"fabric_rdma.{host}.r{rank}.json"


def fabric_rdma_map(chips) -> dict:
    """The KV manager's fabric map for `chips`, each with HostRdmaChipService's fields: per chip its "service" (as in
    kv_manager/include/data_plane/fabric_rdma.hpp) and the "completions" the service owns, which replace that format's
    caller-placed "counters". Leaves out "hosts", the KV managers' own table topology."""
    out = {}
    for chip in chips:
        out[str(chip.asic_id)] = {
            "domain": chip.domain,
            "mesh": chip.mesh_id,
            "chip": chip.chip_id,
            "service": {
                "x": chip.service_x,
                "y": chip.service_y,
                "on_dram": chip.service_on_dram,
                "l1_noc_offset": chip.service_l1_noc_offset,
                "layout": chip.layout_addr,
                "dram_read_alignment": chip.dram_read_alignment,
                "dram_cores": [list(core) for core in chip.dram_cores],
                "entries": {node: list(entries) for node, entries in chip.entries.items()},
                "sources": {str(domain): slot for domain, slot in chip.sources.items()},
                "link_row": chip.link_row,
            },
            "completions": {
                "x": chip.completions_x,
                "y": chip.completions_y,
                "addr": chip.completions_addr,
                "slots": chip.completion_slots,
                "flows": chip.flows_per_slot,
                "own_slot": chip.own_domain_slot,
            },
        }
    return {"chips": out}


class HostRdmaServices:
    """rank names the map fabric_rdma.<host>.r<rank>.json (None: fabric_rdma.<host>.json); give it whenever several
    processes on a host each hold some of its chips."""

    def __init__(self, mesh_device, *, rank: Optional[int] = None):
        self._handle = None
        self.map_path: Optional[Path] = None
        self._published = False
        map_dir = os.environ.get(MAP_DIR_ENV)
        if not map_dir:
            return
        if os.environ.get(FABRIC_HOST_RDMA_ENV, "0") in ("", "0"):
            raise RuntimeError(
                f"{MAP_DIR_ENV} is set but {FABRIC_HOST_RDMA_ENV} is not: the fabric has no host_rdma channel"
            )
        import ttnn

        domain = int(os.environ.get(DOMAIN_ENV, "0"))
        directory = Path(map_dir)
        directory.mkdir(parents=True, exist_ok=True)
        # Publish and unlink in the same directory even if cwd or a directory symlink changes.
        path = directory.resolve(strict=True) / map_file_name(socket.gethostname(), rank)
        if path.exists():
            raise FileExistsError(f"Host RDMA map already exists: {path}. Use a fresh map directory or a unique rank.")
        self._handle = ttnn._ttnn.fabric.start_host_rdma_services(mesh_device, domain)
        self.map_path = path
        try:
            # Preserve native row order. Link the complete file atomically without replacing a competing publisher.
            with tempfile.NamedTemporaryFile(
                mode="w", dir=path.parent, prefix=f".{path.name}.", encoding="utf-8"
            ) as tmp:
                json.dump(fabric_rdma_map(self._handle.chips()), tmp, indent=1)
                tmp.write("\n")
                tmp.flush()
                os.link(tmp.name, path)
                self._published = True
            atexit.register(self.stop)
            from loguru import logger

            logger.info(f"host_rdma services: map {path}: {self._handle.describe()}")
        except BaseException:
            self.stop()
            raise

    @property
    def enabled(self) -> bool:
        return self._handle is not None

    def describe(self) -> Optional[str]:
        return self._handle.describe() if self._handle is not None else None

    def read_completions(self, source: int) -> list:
        """Every chip's counters (one per flow) for the writes from domain `source`, in the map's chip order."""
        return [list(row) for row in self._handle.read_completions(source)] if self._handle is not None else []

    def clear_transfers(self) -> None:
        """Zeroes every local chip's transfer counters. Do this on every rank, with no transfer on its way, before a
        client takes over from another, and after any rank has restarted its services or a client's transfer has timed
        out. Otherwise old counts report new transfers landed too early."""
        if self._handle is not None:
            self._handle.clear_transfers()

    def stop(self) -> None:
        """Removes the map, then stops the services; idempotent."""
        try:
            if self._published:
                # Leave removal pending on failure so a later stop() or atexit can retry.
                self.map_path.unlink(missing_ok=True)
                self._published = False
            atexit.unregister(self.stop)
        finally:
            handle, self._handle = self._handle, None
            if handle is not None:
                handle.stop()

    def __enter__(self) -> "HostRdmaServices":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
