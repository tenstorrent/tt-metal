"""Mesh open/close for the fused decode programs: 1x4 line, FABRIC_1D (fabric on ethernet cores only, all Tensix
cores free for the programs), and the TP line geometry the in-program all-reduce relies on."""
from __future__ import annotations

import ttnn

TP = 4
MESH_SHAPE = (1, TP)
FABRIC_CONFIG = dict(
    config=ttnn.FabricConfig.FABRIC_1D,
    reliability_mode=ttnn.FabricReliabilityMode.STRICT_INIT,
    fabric_tensix_config=ttnn.FabricTensixConfig.DISABLED,
)


def open_mesh(trace_region_size: int = 64 << 20, l1_small_size: int = 24576, worker_l1_size: int | None = None):
    ttnn.set_fabric_config(**FABRIC_CONFIG)
    kw = {}
    if worker_l1_size is not None:
        kw["worker_l1_size"] = worker_l1_size
    try:
        mesh = ttnn.open_mesh_device(
            ttnn.MeshShape(*MESH_SHAPE), l1_small_size=l1_small_size, trace_region_size=trace_region_size, **kw
        )
    except BaseException:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)
        raise
    return mesh


def close_mesh(mesh):
    try:
        ttnn.close_mesh_device(mesh)
    finally:
        ttnn.set_fabric_config(ttnn.FabricConfig.DISABLED)


class Line:
    """The TP line as the fabric sees it (rank r = mesh column r). Checks one hop per neighbour pair in one
    consistent direction, and the link count every neighbour pair offers."""

    def __init__(self, mesh):
        shape = tuple(int(v) for v in mesh.shape)
        if shape != MESH_SHAPE:
            raise ValueError(f"the line needs the {MESH_SHAPE} mesh, got {shape}")
        self.coords = [ttnn.MeshCoordinate(0, r) for r in range(TP)]
        self.nodes = [mesh.get_fabric_node_id(c) for c in self.coords]
        fwd = [ttnn.get_eth_forwarding_direction(mesh, self.nodes[r], self.nodes[r + 1]) for r in range(TP - 1)]
        bwd = [ttnn.get_eth_forwarding_direction(mesh, self.nodes[r + 1], self.nodes[r]) for r in range(TP - 1)]
        if None in fwd or None in bwd or len(set(fwd)) != 1 or len(set(bwd)) != 1 or fwd[0] == bwd[0]:
            raise RuntimeError(f"mesh columns are not the fabric's line: forward {fwd} backward {bwd}")
        counts = {
            len(ttnn.get_forwarding_link_indices(mesh, self.nodes[a], self.nodes[b]))
            for a, b in [(r, r + 1) for r in range(TP - 1)] + [(r + 1, r) for r in range(TP - 1)]
        }
        if len(counts) != 1 or min(counts) < 1:
            raise RuntimeError(f"neighbour pairs offer different link counts: {counts}")
        self.links = counts.pop()
        self.forward_direction, self.backward_direction = fwd[0], bwd[0]


_LINES: dict[int, Line] = {}


def line(mesh) -> Line:
    if id(mesh) not in _LINES:
        _LINES[id(mesh)] = Line(mesh)
    return _LINES[id(mesh)]
