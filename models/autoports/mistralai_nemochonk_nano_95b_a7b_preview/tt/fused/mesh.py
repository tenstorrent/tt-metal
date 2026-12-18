"""Mesh open/close for the fused decode programs (the model's FABRIC_1D_RING mesh, fabric on ethernet cores only,
all Tensix cores free for the programs), and the TP line geometry the in-program all-reduce relies on (the line
sends use the ring's forward/backward links between neighbours only, never the wrap link)."""
from __future__ import annotations

import ttnn

TP = 4
MESH_SHAPE = (1, TP)


# Blackhole Tensix L1: 1536 KB; the default unreserved region starts at align64(MEM_MAP_END 41888 + 69 KB kernel-config
# ring) = 112576, so the default worker L1 is 1460288 B. A smaller worker L1 enlarges the kernel-config ring, which
# lets the dispatcher write the next program's binaries and runtime args while the current one runs (hardware.md:
# program gap ~0.5 us with the ring enlarged by 32 KB, 6-24 us with the default ring).
BH_DEFAULT_WORKER_L1 = 1460288


def worker_l1_for(extra_config_kb: int) -> int:
    return BH_DEFAULT_WORKER_L1 - extra_config_kb * 1024


def open_mesh(trace_region_size: int = 400_000_000, l1_small_size: int = 0, worker_l1_size: int | None = None):
    """The model's mesh (tt/common.py: FABRIC_1D_RING, 8 KB packets): fused programs share the process with it.
    NCF_KCFG_EXTRA_KB (env) enlarges the kernel-config ring for experiments."""
    import os

    from ..common import open_mesh as _open

    if worker_l1_size is None and os.environ.get("NCF_KCFG_EXTRA_KB"):
        # alias of the model's NEMOCHONK_KCFG_EXTRA_KB, which the GDP role reads too (O3 vs Os build)
        os.environ["NEMOCHONK_KCFG_EXTRA_KB"] = os.environ["NCF_KCFG_EXTRA_KB"]
        worker_l1_size = worker_l1_for(int(os.environ["NCF_KCFG_EXTRA_KB"]))

    return _open(trace_region_size=trace_region_size, l1_small_size=l1_small_size, worker_l1_size=worker_l1_size)


def close_mesh(mesh):
    from ..common import close_mesh as _close

    _close(mesh)


class Line:
    """The TP line as the fabric sees it (rank r = mesh column r): fabric nodes, per-hop directions, and the link
    count every neighbour pair offers."""

    def __init__(self, mesh):
        shape = tuple(int(v) for v in mesh.shape)
        if shape[0] != 1 or shape[1] < 2:
            raise ValueError(f"the line needs a 1xN mesh (N >= 2), got {shape}")
        TP = shape[1]  # 4 on the QB2; 2 on one card (tests)
        self.coords = [ttnn.MeshCoordinate(0, r) for r in range(TP)]
        self.nodes = [mesh.get_fabric_node_id(c) for c in self.coords]
        fwd = [ttnn.get_eth_forwarding_direction(mesh, self.nodes[r], self.nodes[r + 1]) for r in range(TP - 1)]
        bwd = [ttnn.get_eth_forwarding_direction(mesh, self.nodes[r + 1], self.nodes[r]) for r in range(TP - 1)]
        # the per-hop eth directions differ along this host's line (measured: forward [0, 3, 1], backward [1, 2, 0]);
        # the 1D routers forward along the mesh line regardless, so only require every neighbour pair connected
        if None in fwd or None in bwd:
            raise RuntimeError(f"mesh columns are not the fabric's line: forward {fwd} backward {bwd}")
        counts = {
            len(ttnn.get_forwarding_link_indices(mesh, self.nodes[a], self.nodes[b]))
            for a, b in [(r, r + 1) for r in range(TP - 1)] + [(r + 1, r) for r in range(TP - 1)]
        }
        if len(counts) != 1 or min(counts) < 1:
            raise RuntimeError(f"neighbour pairs offer different link counts: {counts}")
        self.links = counts.pop()
        self.forward_directions, self.backward_directions = fwd, bwd


_LINES: dict[int, Line] = {}


def line(mesh) -> Line:
    if id(mesh) not in _LINES:
        _LINES[id(mesh)] = Line(mesh)
    return _LINES[id(mesh)]
