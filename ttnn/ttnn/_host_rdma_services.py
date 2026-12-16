# SPDX-FileCopyrightText: © 2026 Tenstorrent USA, Inc.

# SPDX-License-Identifier: Apache-2.0

"""tt-fabric's host RDMA service on every chip a runner holds (tt_metal/fabric/host_rdma), for a KV manager to post
device-to-device writes into.

Off unless TT_METAL_HOST_RDMA_MAP_DIR is set. On, it needs TT_METAL_ENABLE_FABRIC_HOST_RDMA=1 (so the fabric builds its
host_rdma channel) and DRAM programmable cores (Blackhole). It launches one service per local chip and writes the
"chips" half of the KV manager's KV_MANAGER_FABRIC_RDMA_MAP to <dir>/fabric_rdma.<host>[.r<rank>].json. Construct right
after the mesh opens and before the model allocates; leave (or stop()) before the mesh closes, once every KV manager
posting into the services has stopped. Each service runs on a unit submesh, whose creation and close are collective
over the mesh's ranks: every rank of a multi-process mesh must construct and stop one at the same point, with the
same TT_METAL_HOST_RDMA_MAP_DIR setting.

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
                "domains": {str(domain): entry for domain, entry in chip.domains.items()},
                "sources": {str(domain): slot for domain, slot in chip.sources.items()},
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


def _write_atomically(path: Path, doc: dict) -> None:
    tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, path)


class HostRdmaServices:
    """rank names the map fabric_rdma.<host>.r<rank>.json (None: fabric_rdma.<host>.json); give it whenever several
    processes on a host each hold some of its chips."""

    def __init__(self, mesh_device, *, rank: Optional[int] = None):
        self._handle = None
        self.map_path: Optional[Path] = None
        map_dir = os.environ.get(MAP_DIR_ENV)
        if not map_dir:
            return
        if os.environ.get(FABRIC_HOST_RDMA_ENV, "0") in ("", "0"):
            raise RuntimeError(
                f"{MAP_DIR_ENV} is set but {FABRIC_HOST_RDMA_ENV} is not: the fabric has no host_rdma channel"
            )
        import ttnn

        domain = int(os.environ.get(DOMAIN_ENV, "0"))
        path = Path(map_dir) / map_file_name(socket.gethostname(), rank)
        # Fails before any service starts if the directory cannot be made.
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = ttnn._ttnn.fabric.start_host_rdma_services(mesh_device, domain)
        try:
            _write_atomically(path, fabric_rdma_map(handle.chips()))
        except BaseException:
            # No map, so no client can reach the services: stop them rather than leave them running. Stopping is
            # collective over the mesh's ranks, like starting.
            handle.stop()
            raise
        self._handle = handle
        self.map_path = path
        atexit.register(self.stop)
        from loguru import logger

        logger.info(f"host_rdma services: map {path}: {self._handle.describe()}")

    @property
    def enabled(self) -> bool:
        return self._handle is not None

    def describe(self) -> Optional[str]:
        return self._handle.describe() if self._handle is not None else None

    def read_completions(self, source: int) -> list:
        """Every chip's counters (one per flow) for the writes from domain `source`, in the map's chip order."""
        return [list(row) for row in self._handle.read_completions(source)] if self._handle is not None else []

    def stop(self) -> None:
        """Removes the map, then stops the services; idempotent."""
        handle, self._handle = self._handle, None
        if handle is None:
            return
        atexit.unregister(self.stop)
        if self.map_path is not None:
            self.map_path.unlink(missing_ok=True)
        handle.stop()

    def __enter__(self) -> "HostRdmaServices":
        return self

    def __exit__(self, *exc) -> None:
        self.stop()
