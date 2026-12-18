"""Mesh open/close for the fused decode programs (the model's FABRIC_1D_RING mesh, fabric on ethernet cores only,
all Tensix cores free for the programs), and the TP line geometry the in-program all-reduce relies on (the line
sends use the ring's forward/backward links between neighbours only, never the wrap link)."""
from __future__ import annotations

import ttnn

TP = 4
MESH_SHAPE = (1, TP)


def open_mesh(trace_region_size: int = 400_000_000, l1_small_size: int = 0, worker_l1_size: int | None = None):
    """The model's mesh (tt/common.py: FABRIC_1D_RING, 8 KB packets): fused programs share the process with it."""
    from ..common import open_mesh as _open

    return _open(trace_region_size=trace_region_size, l1_small_size=l1_small_size, worker_l1_size=worker_l1_size)


def close_mesh(mesh):
    from ..common import close_mesh as _close

    _close(mesh)


class Line:
    """The TP line as the fabric sees it (rank r = mesh column r): fabric nodes, per-hop directions, and the link
    count every neighbour pair offers."""

    def __init__(self, mesh):
        shape = tuple(int(v) for v in mesh.shape)
        if shape != MESH_SHAPE:
            raise ValueError(f"the line needs the {MESH_SHAPE} mesh, got {shape}")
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
