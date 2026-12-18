# SPDX-License-Identifier: Apache-2.0
"""Helpers for the fused per-layer decode programs (ttnn.generic_op)."""

import torch

import ttnn

GRID_X, GRID_Y = 11, 10
NUM_CORES = GRID_X * GRID_Y

TILE_BYTES = {"bf16": 2048, "fp32": 4096, "bfp8": 1088, "bfp4": 576}
DF = {
    "bf16": ttnn.bfloat16,
    "fp32": ttnn.float32,
    "bfp8": ttnn.bfloat8_b,
    "bfp4": ttnn.bfloat4_b,
}


def core(i):
    """Linear core index -> logical CoreCoord (row-major, x fastest)."""
    return ttnn.CoreCoord(i % GRID_X, i // GRID_X)


def crs(cores):
    return ttnn.CoreRangeSet([ttnn.CoreRange(c, c) for c in cores])


def rect(x0, y0, x1, y1):
    return ttnn.CoreRangeSet([ttnn.CoreRange(ttnn.CoreCoord(x0, y0), ttnn.CoreCoord(x1, y1))])


def all_cores():
    return rect(0, 0, GRID_X - 1, GRID_Y - 1)


class CBAlloc:
    """One-shot circular buffers declared on every core of the program (same L1 address everywhere)."""

    def __init__(self, core_ranges):
        self.core_ranges = core_ranges
        self.ids = {}
        self.descs = []
        self.total = 0

    def add(self, name, fmt, ntiles, cores=None):
        """cores: optional CoreRangeSet subset. A CB that is a remote-write target must be declared on the
        sender cores too (the sender uses its own write pointer as the remote address)."""
        idx = len(self.ids)
        assert idx < 64, "out of CB ids"
        self.ids[name] = idx
        page = TILE_BYTES[fmt]
        f = ttnn.CBFormatDescriptor(buffer_index=idx, data_format=DF[fmt], page_size=page)
        self.descs.append(
            ttnn.CBDescriptor(total_size=page * ntiles, core_ranges=cores or self.core_ranges, format_descriptors=[f])
        )
        self.total += page * ntiles
        return idx

    def named_args(self):
        return [(f"cb_{k}", v) for k, v in self.ids.items()]


def tile_row_tensor(t2d, fmt, mesh, shard=False):
    """Put a [rows, cols] (or [ndev, rows, cols] when shard) torch tensor on the mesh as TILE DRAM interleaved."""
    kw = dict(dtype=DF[fmt], layout=ttnn.TILE_LAYOUT, memory_config=ttnn.DRAM_MEMORY_CONFIG)
    if shard:
        t = ttnn.from_torch(t2d, mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0), **kw)
    else:
        t = ttnn.from_torch(t2d, mesh_mapper=ttnn.ReplicateTensorToMesh(mesh), **kw)
    return ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def const_tiles():
    """Constant bf16 tiles: E_s (ones in column s, s=0..3), P_s (1 at [s,0]: moves column s to column 0),
    Q_s (1 at [0,s]: moves column 0 to column s)."""
    tiles = []
    for s in range(4):
        e = torch.zeros(32, 32)
        e[:, s] = 1.0
        tiles.append(e)
    for s in range(4):
        p = torch.zeros(32, 32)
        p[s, 0] = 1.0
        tiles.append(p)
    for s in range(4):
        q = torch.zeros(32, 32)
        q[0, s] = 1.0
        tiles.append(q)
    for s in range(32):  # P32_s: 1 at [s,0] (column s -> column 0; row 0 -> row s)
        p = torch.zeros(32, 32)
        p[s, 0] = 1.0
        tiles.append(p)
    for s in range(32):  # Q32_s: 1 at [0,s] (row s -> row 0; column 0 -> column s)
        q = torch.zeros(32, 32)
        q[0, s] = 1.0
        tiles.append(q)
    return torch.cat(tiles, dim=1)  # [32, 32*76]


CONST_E, CONST_P, CONST_Q, CONST_P32, CONST_Q32, N_CONST = 0, 4, 8, 12, 44, 76


def f32_bits(x):
    import struct

    return struct.unpack("<I", struct.pack("<f", float(x)))[0]


def ts_tensor(mesh, ncores=110):
    """ROW_MAJOR bf16 DRAM tensor with one 2048-byte page per (core, RISC): written by kernels' ts_flush."""
    t = ttnn.from_torch(
        torch.zeros(mesh.get_num_devices() * 2 * ncores, 1024, dtype=torch.bfloat16),
        dtype=ttnn.bfloat16,
        layout=ttnn.ROW_MAJOR_LAYOUT,
        mesh_mapper=ttnn.ShardTensorToMesh(mesh, dim=0),
        memory_config=ttnn.DRAM_MEMORY_CONFIG,
    )
    return ttnn.to_device(t, mesh, memory_config=ttnn.DRAM_MEMORY_CONFIG)


def ts_read(t, mesh, ncores=110):
    """-> int64 numpy [chip, core, risc(0 NCRISC, 1 BRISC), 256] wall-clock stamps."""
    x = ttnn.to_torch(t, mesh_composer=ttnn.ConcatMeshToTensor(mesh, dim=0)).contiguous()
    return x.view(torch.int64).view(mesh.get_num_devices(), ncores, 2, 256).numpy()
